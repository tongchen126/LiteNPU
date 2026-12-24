#!/usr/bin/env python3
#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Export HuggingFace Decoder-Only LLMs to LiteNPU W4A8 + ONNX Runtime Bundles.

Architecture ("1-Homogeneous Per-Token Dynamic W4A8 4-Island Split"):
  * Modern LLMs exhibit "Massive Activations" (BOS attention sinks reaching
    1,700–26,000 while normal tokens remain in ±5–100). Keeping the residual
    stream (`Add`, `RMSNorm`, `SwiGLU`, `RoPE`, `GQA`) in FP32 on host ORT
    (<0.2% of FLOPs) while delegating ALL 7 linear projections per decoder
    layer (~99.8% of MACs and 99.9% of weights) to 4 pure-linear 1-homogeneous
    `W4A8 MatMulNBits` `LiteNPUSubgraph` islands gives true per-token dynamic
    INT8 activation scaling on static-scale NPU hardware with zero RTL changes:
      ``x @ W^T == alpha * ((x / alpha) @ W^T)``,  ``alpha = max(|x|) + 1e-6``
      1. `layer_{i:02d}_qkv`:     `u1 [M, D] -> (q_u, k_u, v_u)` (3 outputs)
      2. `layer_{i:02d}_o`:       `u2 [M, D_q] -> o_u`
      3. `layer_{i:02d}_gate_up`: `u3 [M, D] -> (gate_u, up_u)` (2 outputs)
      4. `layer_{i:02d}_down`:    `u4 [M, FFN] -> down_u`
  * Each island uses fixed input scale `1/127` (`u in [-1, +1]`), asymmetric
    per-group `UINT4` (`block_size=32`), SmoothQuant migration folded into
    `RMSNorm` + `Q/K/V` and `Gate/Up`, and bounded unit-input output scales.
  * Each island compiles `{M=1, M=prefill_m}` sibling `.pkg.bin` files sharing
    `1x` read-only weight/epilogue VRAM BOs via `litenpu_model_load_buffer_shared`.
  * Pure-NumPy memory-mapped `.safetensors` reader (no `torch` dependency),
    layer-streaming export, external `model.onnx.data`, and external per-island
    `.pkg.bin` files scale cleanly from `135M` to `7B+` models.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import importlib.util
import json
import math
import mmap
import os
from pathlib import Path
import struct
import sys
import time
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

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

from litenpu.adapters import (
    LITENPU_CUSTOM_OP_DOMAIN,
    LITENPU_CUSTOM_OP_NAME,
)
from litenpu.adapters.parallel_policy import resolve_parallel_profile
from litenpu.common import HardwareConfig, get_build_dir, load_hw_config_from_dir
from litenpu.demo.app_common.llm.llm_common import (
    CALIBRATION_PROMPTS as _CALIBRATION_PROMPTS,
    DEFAULT_HF_ENDPOINT,
    LlmConfig,
    UNIT_INPUT_SCALE,
    build_genai_config_dict,
    build_prepacked_w4_island_onnx,
    compile_planned_w4_islands_batch,
    dequant_w4_group_asym as _dequant_w4_group_asym,
    download_hub_file as _download_file,
    load_hf_tokenizer,
    make_llm_policy_signal_model,
    quantize_w4_group_asym,
    unit_output_scale as _unit_output_scale,
)


# --------------------------------------------------------------------------- #
# Pure-NumPy Memory-Mapped SafeTensors Store                                  #
# --------------------------------------------------------------------------- #


def _decode_safetensors_bytes(raw: memoryview, dtype_str: str, shape: list[int]) -> np.ndarray:
    """Decode raw safetensors bytes (`BF16`, `F16`, `F32`) into contiguous float32."""
    if dtype_str == "F32":
        return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
    if dtype_str == "F16":
        return np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
    if dtype_str == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
        return (u16.astype(np.uint32) << 16).view(np.float32)
    raise ValueError(f"Unsupported safetensors dtype '{dtype_str}'.")


class SafeTensorsStore:
    """Memory-mapped reader supporting single and sharded `.safetensors` files."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = Path(model_dir)
        self._files: list[Any] = []
        self._mmaps: dict[str, tuple[mmap.mmap, int]] = {}
        self._index: dict[str, tuple[str, str, list[int], int, int]] = {}

        idx_path = self.model_dir / "model.safetensors.index.json"
        if idx_path.is_file():
            idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
            shard_names = sorted(set(idx_data["weight_map"].values()))
            for shard in shard_names:
                self._register_file(self.model_dir / shard)
        else:
            single = self.model_dir / "model.safetensors"
            if not single.is_file():
                raise FileNotFoundError(
                    f"Neither model.safetensors nor model.safetensors.index.json found in {self.model_dir}"
                )
            self._register_file(single)

    def _register_file(self, path: Path) -> None:
        f = open(path, "rb")
        self._files.append(f)
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        hdr_len = struct.unpack("<Q", mm[:8])[0]
        header = json.loads(mm[8 : 8 + hdr_len].decode("utf-8"))
        data_base = 8 + hdr_len
        key = path.name
        self._mmaps[key] = (mm, data_base)
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            off0, off1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            self._index[name] = (
                key,
                str(meta["dtype"]),
                [int(d) for d in meta["shape"]],
                off0,
                off1,
            )

    def has(self, name: str) -> bool:
        return name in self._index

    def get_f32(self, name: str) -> np.ndarray:
        shard, dtype_str, shape, off0, off1 = self._index[name]
        mm, base = self._mmaps[shard]
        view = memoryview(mm)[base + off0 : base + off1]
        try:
            return _decode_safetensors_bytes(view, dtype_str, shape)
        finally:
            view.release()

    def close(self) -> None:
        for mm, _ in self._mmaps.values():
            mm.close()
        self._mmaps.clear()
        for f in self._files:
            f.close()
        self._files.clear()

    def __enter__(self) -> SafeTensorsStore:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def download_hf_model(
    repo_id: str,
    dest_dir: Path,
    hf_endpoint: str | None = None,
) -> Path:
    """Download HuggingFace/ModelScope config, tokenizer, and safetensors shards."""
    base = (hf_endpoint or os.environ.get("HF_ENDPOINT") or DEFAULT_HF_ENDPOINT).rstrip("/")
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    rev = "master" if "modelscope" in base.lower() else "main"

    def _url(filename: str) -> str:
        return f"{base}/{repo_id}/resolve/{rev}/{filename}"

    _download_file(_url("config.json"), dest_dir / "config.json", optional=False)
    for opt in ("tokenizer.json", "tokenizer_config.json", "generation_config.json"):
        _download_file(_url(opt), dest_dir / opt, optional=True)

    if _download_file(_url("model.safetensors.index.json"), dest_dir / "model.safetensors.index.json", optional=True):
        idx = json.loads((dest_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
        for shard in sorted(set(idx["weight_map"].values())):
            _download_file(_url(shard), dest_dir / shard, optional=False)
    else:
        _download_file(_url("model.safetensors"), dest_dir / "model.safetensors", optional=False)
    return dest_dir


# --------------------------------------------------------------------------- #
# Per-Token Dynamic Calibration Helpers                                       #
# --------------------------------------------------------------------------- #

def _rmsnorm_np(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + np.float32(eps))
    return (x / rms) * w


def _rope_tables_np(
    max_pos: int,
    head_dim: int,
    theta: float,
    rope_scaling: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / float(head_dim)))
    if rope_scaling and str(rope_scaling.get("rope_type", rope_scaling.get("type", ""))) == "llama3":
        factor = float(rope_scaling.get("factor", 8.0))
        low_f = float(rope_scaling.get("low_freq_factor", 1.0))
        high_f = float(rope_scaling.get("high_freq_factor", 4.0))
        old_ctx = float(rope_scaling.get("original_max_position_embeddings", 8192.0))
        low_wavelen = old_ctx / low_f
        high_wavelen = old_ctx / high_f
        new_freqs = []
        for f in inv_freq:
            wavelen = 2.0 * math.pi / float(f)
            if wavelen < high_wavelen:
                new_freqs.append(f)
            elif wavelen > low_wavelen:
                new_freqs.append(f / factor)
            else:
                smooth = (old_ctx / wavelen - low_f) / (high_f - low_f)
                new_freqs.append((1.0 - smooth) * (f / factor) + smooth * f)
        inv_freq = np.asarray(new_freqs, dtype=np.float64)
    pos = np.arange(max_pos, dtype=np.float64)
    freqs = np.outer(pos, inv_freq)
    return np.cos(freqs).astype(np.float32), np.sin(freqs).astype(np.float32)


def _apply_rope_np(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    c = cos[None, :, :]
    s = sin[None, :, :]
    return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)


def _unit_normalize_rows(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    alpha = np.max(np.abs(x), axis=-1, keepdims=True) + np.float32(1e-6)
    return (x / alpha).astype(np.float32), alpha.astype(np.float32)


@dataclass
class LayerCalibData:
    out_scales: dict[str, float]
    pre_smooth: np.ndarray
    post_smooth: np.ndarray
    lm_head_out_scale: float | None = None


def _tokenize_calibration_prompts(
    model_dir: Path, cfg: LlmConfig, max_tokens: int = 32
) -> list[np.ndarray]:
    tok_path = model_dir / "tokenizer.json"
    seqs: list[np.ndarray] = []
    if tok_path.is_file():
        try:
            tok = load_hf_tokenizer(tok_path)
            for prompt in _CALIBRATION_PROMPTS:
                ids = tok.encode(prompt).ids[:max_tokens]
                if len(ids) >= 4:
                    seqs.append(np.asarray(ids, dtype=np.int64))
        except Exception:
            seqs = []
    if not seqs:
        rng = np.random.default_rng(1234)
        for _ in range(4):
            seqs.append(rng.integers(0, cfg.vocab_size, size=(16,), dtype=np.int64))
    return seqs


def calibrate_llm_layers(
    store: SafeTensorsStore,
    cfg: LlmConfig,
    model_dir: Path,
    *,
    smooth_alpha: float = 0.5,
    block_size: int = 32,
    calibrate_lm_head: bool = False,
) -> list[LayerCalibData]:
    """Stream layer-by-layer SmoothQuant + unit-input output scale calibration."""
    seqs = _tokenize_calibration_prompts(model_dir, cfg)
    embed = store.get_f32("model.embed_tokens.weight")
    hiddens = [embed[ids] for ids in seqs]
    if not calibrate_lm_head:
        del embed

    max_s = max(h.shape[0] for h in hiddens)
    cos_all, sin_all = _rope_tables_np(max(max_s, 64), cfg.head_dim, cfg.rope_theta, cfg.rope_scaling)
    n_rep = cfg.num_attention_heads // cfg.num_key_value_heads
    inv_sqrt_d = np.float32(1.0 / np.sqrt(float(cfg.head_dim)))

    calib_list: list[LayerCalibData] = []
    for i in range(cfg.num_hidden_layers):
        pfx = f"model.layers.{i}"
        rms1_w = store.get_f32(f"{pfx}.input_layernorm.weight")
        wq = store.get_f32(f"{pfx}.self_attn.q_proj.weight")
        wk = store.get_f32(f"{pfx}.self_attn.k_proj.weight")
        wv = store.get_f32(f"{pfx}.self_attn.v_proj.weight")
        bq = store.get_f32(f"{pfx}.self_attn.q_proj.bias") if store.has(f"{pfx}.self_attn.q_proj.bias") else None
        bk = store.get_f32(f"{pfx}.self_attn.k_proj.bias") if store.has(f"{pfx}.self_attn.k_proj.bias") else None
        bv = store.get_f32(f"{pfx}.self_attn.v_proj.bias") if store.has(f"{pfx}.self_attn.v_proj.bias") else None
        wo = store.get_f32(f"{pfx}.self_attn.o_proj.weight")
        bo = store.get_f32(f"{pfx}.self_attn.o_proj.bias") if store.has(f"{pfx}.self_attn.o_proj.bias") else None
        rms2_w = store.get_f32(f"{pfx}.post_attention_layernorm.weight")
        wgate = store.get_f32(f"{pfx}.mlp.gate_proj.weight")
        wup = store.get_f32(f"{pfx}.mlp.up_proj.weight")
        wdown = store.get_f32(f"{pfx}.mlp.down_proj.weight")
        q_norm_w = store.get_f32(f"{pfx}.self_attn.q_norm.weight") if store.has(f"{pfx}.self_attn.q_norm.weight") else None
        k_norm_w = store.get_f32(f"{pfx}.self_attn.k_norm.weight") if store.has(f"{pfx}.self_attn.k_norm.weight") else None

        x_cat = np.concatenate(hiddens, axis=0)
        rms1_cat = _rmsnorm_np(x_cat, rms1_w, cfg.rms_norm_eps)

        if smooth_alpha > 0.0:
            act_max1 = np.maximum(np.max(np.abs(rms1_cat), axis=0), 1e-4)
            w_max1 = np.maximum(
                np.maximum(np.max(np.abs(wq), axis=0), np.max(np.abs(wk), axis=0)),
                np.maximum(np.max(np.abs(wv), axis=0), 1e-4),
            )
            pre_smooth = np.clip(
                (act_max1 ** smooth_alpha) / (w_max1 ** (1.0 - smooth_alpha)), 0.15, 6.0
            ).astype(np.float32)
        else:
            pre_smooth = np.ones((cfg.hidden_size,), dtype=np.float32)

        wq_q = _dequant_w4_group_asym(*quantize_w4_group_asym(wq * pre_smooth[None, :], block_size), *wq.shape, block_size)
        wk_q = _dequant_w4_group_asym(*quantize_w4_group_asym(wk * pre_smooth[None, :], block_size), *wk.shape, block_size)
        wv_q = _dequant_w4_group_asym(*quantize_w4_group_asym(wv * pre_smooth[None, :], block_size), *wv.shape, block_size)

        u1_cat, _ = _unit_normalize_rows(rms1_cat / pre_smooth[None, :])
        s_q = _unit_output_scale(u1_cat @ wq_q.T)
        s_k = _unit_output_scale(u1_cat @ wk_q.T)
        s_v = _unit_output_scale(u1_cat @ wv_q.T)

        attn_list = []
        for h in hiddens:
            s_len = h.shape[0]
            h_rms = _rmsnorm_np(h, rms1_w / pre_smooth, cfg.rms_norm_eps)
            u1, a1 = _unit_normalize_rows(h_rms)
            q = (u1 @ wq_q.T) * a1 + (bq if bq is not None else 0.0)
            k = (u1 @ wk_q.T) * a1 + (bk if bk is not None else 0.0)
            v = (u1 @ wv_q.T) * a1 + (bv if bv is not None else 0.0)

            qh = q.reshape(s_len, cfg.num_attention_heads, cfg.head_dim).transpose(1, 0, 2)
            kh = k.reshape(s_len, cfg.num_key_value_heads, cfg.head_dim).transpose(1, 0, 2)
            vh = v.reshape(s_len, cfg.num_key_value_heads, cfg.head_dim).transpose(1, 0, 2)
            if q_norm_w is not None:
                qh = _rmsnorm_np(qh, q_norm_w, cfg.rms_norm_eps)
            if k_norm_w is not None:
                kh = _rmsnorm_np(kh, k_norm_w, cfg.rms_norm_eps)
            qh = _apply_rope_np(qh, cos_all[:s_len], sin_all[:s_len])
            kh = _apply_rope_np(kh, cos_all[:s_len], sin_all[:s_len])
            if n_rep > 1:
                kh = np.repeat(kh, n_rep, axis=0)
                vh = np.repeat(vh, n_rep, axis=0)
            scores = np.matmul(qh, kh.transpose(0, 2, 1)) * inv_sqrt_d
            mask = np.triu(np.full((s_len, s_len), -1e9, dtype=np.float32), k=1)
            scores = scores + mask[None, :, :]
            scores = scores - np.max(scores, axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs = probs / np.sum(probs, axis=-1, keepdims=True)
            ctx = np.matmul(probs, vh).transpose(1, 0, 2).reshape(s_len, cfg.num_attention_heads * cfg.head_dim)
            attn_list.append(ctx)

        attn_cat = np.concatenate(attn_list, axis=0)
        wo_q = _dequant_w4_group_asym(*quantize_w4_group_asym(wo, block_size), *wo.shape, block_size)
        u2_cat, a2_cat = _unit_normalize_rows(attn_cat)
        o_u_cat = u2_cat @ wo_q.T
        s_o = _unit_output_scale(o_u_cat)
        h1_cat = x_cat + o_u_cat * a2_cat + (bo if bo is not None else 0.0)
        h1_rms_cat = _rmsnorm_np(h1_cat, rms2_w, cfg.rms_norm_eps)

        if smooth_alpha > 0.0:
            act_max2 = np.maximum(np.max(np.abs(h1_rms_cat), axis=0), 1e-4)
            w_max2 = np.maximum(
                np.max(np.abs(wgate), axis=0),
                np.maximum(np.max(np.abs(wup), axis=0), 1e-4),
            )
            post_smooth = np.clip(
                (act_max2 ** smooth_alpha) / (w_max2 ** (1.0 - smooth_alpha)), 0.15, 6.0
            ).astype(np.float32)
        else:
            post_smooth = np.ones((cfg.hidden_size,), dtype=np.float32)

        wgate_q = _dequant_w4_group_asym(*quantize_w4_group_asym(wgate * post_smooth[None, :], block_size), *wgate.shape, block_size)
        wup_q = _dequant_w4_group_asym(*quantize_w4_group_asym(wup * post_smooth[None, :], block_size), *wup.shape, block_size)
        wdown_q = _dequant_w4_group_asym(*quantize_w4_group_asym(wdown, block_size), *wdown.shape, block_size)

        u3_cat, a3_cat = _unit_normalize_rows(h1_rms_cat / post_smooth[None, :])
        gate_u_cat = u3_cat @ wgate_q.T
        up_u_cat = u3_cat @ wup_q.T
        s_gate = _unit_output_scale(gate_u_cat)
        s_up = _unit_output_scale(up_u_cat)

        gate_cat = gate_u_cat * a3_cat
        up_cat = up_u_cat * a3_cat
        sw_cat = (gate_cat / (1.0 + np.exp(-np.clip(gate_cat, -30.0, 30.0)))) * up_cat
        u4_cat, a4_cat = _unit_normalize_rows(sw_cat)
        down_u_cat = u4_cat @ wdown_q.T
        s_down = _unit_output_scale(down_u_cat)
        y_cat = h1_cat + down_u_cat * a4_cat

        out_scales = {
            "q": s_q,
            "k": s_k,
            "v": s_v,
            "o": s_o,
            "gate": s_gate,
            "up": s_up,
            "down": s_down,
        }
        calib_list.append(LayerCalibData(out_scales=out_scales, pre_smooth=pre_smooth, post_smooth=post_smooth))

        next_hiddens: list[np.ndarray] = []
        off = 0
        for h in hiddens:
            s_len = h.shape[0]
            next_hiddens.append(y_cat[off : off + s_len])
            off += s_len
        hiddens = next_hiddens

    if calibrate_lm_head and calib_list:
        final_norm_w = store.get_f32("model.norm.weight")
        if not cfg.tie_word_embeddings and store.has("lm_head.weight"):
            lm_w = store.get_f32("lm_head.weight")
        else:
            lm_w = embed
        z_cat = np.concatenate(hiddens, axis=0)
        if z_cat.shape[0] > 16:
            sel = np.unique(np.linspace(0, z_cat.shape[0] - 1, num=16).round().astype(np.int64))
            z_sel = z_cat[sel]
        else:
            z_sel = z_cat
        h_norm = _rmsnorm_np(z_sel, final_norm_w, cfg.rms_norm_eps)
        u_lm, _ = _unit_normalize_rows(h_norm)
        lm_w_q = _dequant_w4_group_asym(
            *quantize_w4_group_asym(lm_w, block_size), *lm_w.shape, block_size
        )
        lm_scale = float(_unit_output_scale(u_lm @ lm_w_q.T))
        last = calib_list[-1]
        calib_list[-1] = LayerCalibData(
            out_scales=last.out_scales,
            pre_smooth=last.pre_smooth,
            post_smooth=last.post_smooth,
            lm_head_out_scale=lm_scale,
        )
        del lm_w, lm_w_q
    if calibrate_lm_head:
        del embed

    return calib_list


# --------------------------------------------------------------------------- #
# Pure-Linear 1-Homogeneous W4A8 Island Builder & Parallel Compiler           #
# --------------------------------------------------------------------------- #

def build_linear_w4_island_onnx(
    m_rows: int,
    in_dim: int,
    projections: list[tuple[str, np.ndarray, float]],
    *,
    graph_name: str = "linear_w4",
    block_size: int = 32,
) -> onnx.ModelProto:
    """Build a pure-linear 1-homogeneous W4A8 `MatMulNBits` island (`in_scale = 1/127`).

    Each entry in `projections` is `(output_name, w_nk [N, K], out_scale_f32)`.
    All outputs share the single unit-normalized input `u [m_rows, in_dim]`.
    """
    nodes: list[onnx.NodeProto] = []
    inits: list[onnx.TensorProto] = [
        numpy_helper.from_array(np.array(UNIT_INPUT_SCALE, dtype=np.float32), "u_in_sc"),
        numpy_helper.from_array(np.array(0, dtype=np.int8), "u_in_zp"),
    ]
    nodes.append(helper.make_node("QuantizeLinear", ["u", "u_in_sc", "u_in_zp"], ["u_q"]))
    nodes.append(helper.make_node("DequantizeLinear", ["u_q", "u_in_sc", "u_in_zp"], ["u_dq"]))

    out_infos: list[onnx.ValueInfoProto] = []
    for out_name, w_nk, out_scale in projections:
        n_dim, k_dim = int(w_nk.shape[0]), int(w_nk.shape[1])
        if k_dim != int(in_dim):
            raise ValueError(f"Projection '{out_name}' K={k_dim} != in_dim={in_dim}.")
        b_pack, scales, zp = quantize_w4_group_asym(w_nk, block_size=block_size)
        inits.extend([
            numpy_helper.from_array(b_pack, f"{out_name}_B"),
            numpy_helper.from_array(scales, f"{out_name}_S"),
            numpy_helper.from_array(zp, f"{out_name}_Z"),
            numpy_helper.from_array(np.array(float(out_scale), dtype=np.float32), f"{out_name}_sc"),
            numpy_helper.from_array(np.array(0, dtype=np.int8), f"{out_name}_zp"),
        ])
        nodes.append(
            helper.make_node(
                "MatMulNBits",
                ["u_dq", f"{out_name}_B", f"{out_name}_S", f"{out_name}_Z"],
                [f"{out_name}_mm"],
                name=f"{out_name}_proj",
                domain="com.microsoft",
                K=k_dim,
                N=n_dim,
                bits=4,
                block_size=int(block_size),
            )
        )
        nodes.append(
            helper.make_node("QuantizeLinear", [f"{out_name}_mm", f"{out_name}_sc", f"{out_name}_zp"], [f"{out_name}_q"])
        )
        nodes.append(
            helper.make_node("DequantizeLinear", [f"{out_name}_q", f"{out_name}_sc", f"{out_name}_zp"], [out_name])
        )
        out_infos.append(helper.make_tensor_value_info(out_name, TensorProto.FLOAT, [m_rows, n_dim]))

    graph = helper.make_graph(
        nodes,
        graph_name,
        [helper.make_tensor_value_info("u", TensorProto.FLOAT, [m_rows, in_dim])],
        out_infos,
        initializer=inits,
    )
    return helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)],
        ir_version=8,
    )


# --------------------------------------------------------------------------- #
# Stateful KV-Cache Top-Level ONNX Graph Builder                              #
# --------------------------------------------------------------------------- #

def _add_rmsnorm_opset17(
    nodes: list[onnx.NodeProto],
    inits: list[onnx.TensorProto],
    inp: str,
    weight_f32: np.ndarray,
    eps: float,
    prefix: str,
) -> str:
    inits.append(numpy_helper.from_array(weight_f32.astype(np.float32), f"{prefix}_w"))
    inits.append(numpy_helper.from_array(np.array(eps, dtype=np.float32), f"{prefix}_eps"))
    nodes.append(helper.make_node("Mul", [inp, inp], [f"{prefix}_sq"]))
    nodes.append(helper.make_node("ReduceMean", [f"{prefix}_sq"], [f"{prefix}_mean"], axes=[-1], keepdims=1))
    nodes.append(helper.make_node("Add", [f"{prefix}_mean", f"{prefix}_eps"], [f"{prefix}_var"]))
    nodes.append(helper.make_node("Sqrt", [f"{prefix}_var"], [f"{prefix}_std"]))
    nodes.append(helper.make_node("Div", [inp, f"{prefix}_std"], [f"{prefix}_norm"]))
    nodes.append(helper.make_node("Mul", [f"{prefix}_norm", f"{prefix}_w"], [f"{prefix}_out"]))
    return f"{prefix}_out"


def _add_per_token_unit_norm(
    nodes: list[onnx.NodeProto],
    inp: str,
    prefix: str,
) -> tuple[str, str]:
    """Normalize each token row `x` to `u = x / alpha in [-1, +1]`, returning `(u, alpha)`."""
    nodes.append(helper.make_node("Abs", [inp], [f"{prefix}_abs"]))
    nodes.append(helper.make_node("ReduceMax", [f"{prefix}_abs"], [f"{prefix}_rmax"], axes=[-1], keepdims=1))
    nodes.append(helper.make_node("Add", [f"{prefix}_rmax", "const_norm_eps"], [f"{prefix}_alpha"]))
    nodes.append(helper.make_node("Div", [inp, f"{prefix}_alpha"], [f"{prefix}_u"]))
    return f"{prefix}_u", f"{prefix}_alpha"


def build_stateful_llm_onnx(
    store: SafeTensorsStore,
    cfg: LlmConfig,
    calibs: list[LayerCalibData],
    pkg_rel_paths: list[dict[str, Any]],
    *,
    max_seq_len: int = 2048,
    lm_head_dtype: str = "fp16",
    block_size: int = 32,
    lm_head_pkg: dict[str, Any] | None = None,
    lm_head_out_scale: float | None = None,
) -> onnx.ModelProto:
    """Assemble the top-level stateful KV-cache ONNX model with per-token dynamic W4A8 islands."""
    nodes: list[onnx.NodeProto] = []
    inits: list[onnx.TensorProto] = []
    value_infos: list[onnx.ValueInfoProto] = []
    inputs: list[onnx.ValueInfoProto] = [
        helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["B", "S"]),
        helper.make_tensor_value_info("position_ids", TensorProto.INT64, ["B", "S"]),
    ]
    outputs: list[onnx.ValueInfoProto] = [
        helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["B", "S", cfg.vocab_size]),
    ]

    q_dim = cfg.num_attention_heads * cfg.head_dim
    kv_dim = cfg.num_key_value_heads * cfg.head_dim
    ffn_dim = cfg.intermediate_size
    n_rep = cfg.num_attention_heads // cfg.num_key_value_heads
    inv_sqrt_d = np.float32(1.0 / np.sqrt(float(cfg.head_dim)))

    cos_tbl, sin_tbl = _rope_tables_np(
        min(cfg.max_position_embeddings, max_seq_len), cfg.head_dim, cfg.rope_theta, cfg.rope_scaling
    )
    inits.extend([
        numpy_helper.from_array(cos_tbl, "rope_cos_table"),
        numpy_helper.from_array(sin_tbl, "rope_sin_table"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "const_axis1"),
        numpy_helper.from_array(np.array([2], dtype=np.int64), "const_axis2"),
        numpy_helper.from_array(np.array([0], dtype=np.int64), "const_zero_i64"),
        numpy_helper.from_array(np.array(0, dtype=np.int64), "const_zero_s"),
        numpy_helper.from_array(np.array(1, dtype=np.int64), "const_one_s"),
        numpy_helper.from_array(np.array([0, 0, cfg.num_attention_heads, cfg.head_dim], dtype=np.int64), "shape_q_4d"),
        numpy_helper.from_array(np.array([0, 0, cfg.num_key_value_heads, cfg.head_dim], dtype=np.int64), "shape_kv_4d"),
        numpy_helper.from_array(np.array([0, 0, q_dim], dtype=np.int64), "shape_attn_3d"),
        numpy_helper.from_array(np.array(inv_sqrt_d, dtype=np.float32), "const_inv_sqrt_d"),
        numpy_helper.from_array(np.array(-1e9, dtype=np.float32), "const_neg_inf"),
        numpy_helper.from_array(np.array(0.0, dtype=np.float32), "const_zero_f32"),
        numpy_helper.from_array(np.array(1e-6, dtype=np.float32), "const_norm_eps"),
        numpy_helper.from_array(np.array([cfg.head_dim // 2, cfg.head_dim // 2], dtype=np.int64), "const_rope_split"),
        numpy_helper.from_array(np.array([1, 1, 1, -1], dtype=np.int64), "shape_key_pos"),
        numpy_helper.from_array(np.array([1, 3], dtype=np.int64), "const_axes_1_3"),
    ])
    if n_rep > 1:
        inits.extend([
            numpy_helper.from_array(np.array([1, 1, n_rep, 1, 1], dtype=np.int64), "const_kv_tile"),
            numpy_helper.from_array(np.array([0, cfg.num_attention_heads, -1, cfg.head_dim], dtype=np.int64), "shape_kv_rep"),
        ])

    embed_f32 = store.get_f32("model.embed_tokens.weight")
    inits.append(numpy_helper.from_array(embed_f32.astype(np.float16), "embed_tokens_f16"))
    nodes.append(helper.make_node("Gather", ["embed_tokens_f16", "input_ids"], ["h0_f16"], axis=0))
    nodes.append(helper.make_node("Cast", ["h0_f16"], ["h_0"], to=TensorProto.FLOAT))
    value_infos.append(helper.make_tensor_value_info("h_0", TensorProto.FLOAT, ["B", "S", cfg.hidden_size]))

    nodes.append(helper.make_node("Gather", ["rope_cos_table", "position_ids"], ["rope_cos_3d"], axis=0))
    nodes.append(helper.make_node("Gather", ["rope_sin_table", "position_ids"], ["rope_sin_3d"], axis=0))
    nodes.append(helper.make_node("Unsqueeze", ["rope_cos_3d", "const_axis1"], ["rope_cos"]))
    nodes.append(helper.make_node("Unsqueeze", ["rope_sin_3d", "const_axis1"], ["rope_sin"]))
    nodes.append(helper.make_node("Unsqueeze", ["position_ids", "const_axes_1_3"], ["q_pos_4d"]))

    def _npu_attrs(island_key: str, m1_key: str, m32_key: str, layer_pkgs: dict[str, Any]) -> dict[str, Any]:
        explicit = layer_pkgs.get(f"{island_key}_attrs")
        if isinstance(explicit, dict):
            return dict(explicit)
        attrs: dict[str, Any] = {
            "fallback_policy": "disabled",
            "litenpu_pkg_path": layer_pkgs[m1_key],
        }
        if layer_pkgs.get(m32_key):
            attrs["litenpu_pkg_prefill_path"] = layer_pkgs[m32_key]
        return attrs

    h_cur = "h_0"
    for i in range(cfg.num_hidden_layers):
        pfx = f"model.layers.{i}"
        pk_in, pv_in = f"past_key_values.{i}.key", f"past_key_values.{i}.value"
        pk_out, pv_out = f"present.{i}.key", f"present.{i}.value"
        inputs.append(helper.make_tensor_value_info(pk_in, TensorProto.FLOAT, ["B", cfg.num_key_value_heads, "past_S", cfg.head_dim]))
        inputs.append(helper.make_tensor_value_info(pv_in, TensorProto.FLOAT, ["B", cfg.num_key_value_heads, "past_S", cfg.head_dim]))
        outputs.append(helper.make_tensor_value_info(pk_out, TensorProto.FLOAT, ["B", cfg.num_key_value_heads, "total_S", cfg.head_dim]))
        outputs.append(helper.make_tensor_value_info(pv_out, TensorProto.FLOAT, ["B", cfg.num_key_value_heads, "total_S", cfg.head_dim]))

        # 1. Host RMSNorm1 (SmoothQuant pre_smooth folded) + per-token unit norm -> Island 1: QKV
        rms1_w = store.get_f32(f"{pfx}.input_layernorm.weight") / calibs[i].pre_smooth
        hr1 = _add_rmsnorm_opset17(nodes, inits, h_cur, rms1_w, cfg.rms_norm_eps, f"l{i}_rms1")
        u1, alpha1 = _add_per_token_unit_norm(nodes, hr1, f"l{i}_u1")

        qu, ku, vu = f"l{i}_q_u", f"l{i}_k_u", f"l{i}_v_u"
        nodes.append(
            helper.make_node(
                LITENPU_CUSTOM_OP_NAME,
                [u1],
                [qu, ku, vu],
                name=f"layer_{i:02d}_qkv",
                domain=LITENPU_CUSTOM_OP_DOMAIN,
                **_npu_attrs("qkv", "qkv_m1", "qkv_m32", pkg_rel_paths[i]),
            )
        )
        value_infos.extend([
            helper.make_tensor_value_info(qu, TensorProto.FLOAT, ["B", "S", q_dim]),
            helper.make_tensor_value_info(ku, TensorProto.FLOAT, ["B", "S", kv_dim]),
            helper.make_tensor_value_info(vu, TensorProto.FLOAT, ["B", "S", kv_dim]),
        ])

        # Rescale by alpha1 + optional FP32 bias
        q_flat, k_flat, v_flat = f"l{i}_q_sc", f"l{i}_k_sc", f"l{i}_v_sc"
        nodes.append(helper.make_node("Mul", [qu, alpha1], [q_flat]))
        nodes.append(helper.make_node("Mul", [ku, alpha1], [k_flat]))
        nodes.append(helper.make_node("Mul", [vu, alpha1], [v_flat]))
        for proj_k, cur_t in (("q_proj", q_flat), ("k_proj", k_flat), ("v_proj", v_flat)):
            bkey = f"{pfx}.self_attn.{proj_k}.bias"
            if store.has(bkey):
                bname = f"l{i}_{proj_k}_b"
                inits.append(numpy_helper.from_array(store.get_f32(bkey), bname))
                out_t = f"l{i}_{proj_k}_b_out"
                nodes.append(helper.make_node("Add", [cur_t, bname], [out_t]))
                if proj_k == "q_proj":
                    q_flat = out_t
                elif proj_k == "k_proj":
                    k_flat = out_t
                else:
                    v_flat = out_t

        # Attention: Reshape -> optional q/k norm -> RoPE -> KV Concat -> GQA SDPA
        nodes.append(helper.make_node("Reshape", [q_flat, "shape_q_4d"], [f"l{i}_q4d"]))
        nodes.append(helper.make_node("Reshape", [k_flat, "shape_kv_4d"], [f"l{i}_k4d"]))
        nodes.append(helper.make_node("Reshape", [v_flat, "shape_kv_4d"], [f"l{i}_v4d"]))

        q_pre_t, k_pre_t = f"l{i}_q4d", f"l{i}_k4d"
        if store.has(f"{pfx}.self_attn.q_norm.weight"):
            q_pre_t = _add_rmsnorm_opset17(nodes, inits, q_pre_t, store.get_f32(f"{pfx}.self_attn.q_norm.weight"), cfg.rms_norm_eps, f"l{i}_qnorm")
        if store.has(f"{pfx}.self_attn.k_norm.weight"):
            k_pre_t = _add_rmsnorm_opset17(nodes, inits, k_pre_t, store.get_f32(f"{pfx}.self_attn.k_norm.weight"), cfg.rms_norm_eps, f"l{i}_knorm")

        nodes.append(helper.make_node("Transpose", [q_pre_t], [f"l{i}_qh"], perm=[0, 2, 1, 3]))
        nodes.append(helper.make_node("Transpose", [k_pre_t], [f"l{i}_kh"], perm=[0, 2, 1, 3]))
        nodes.append(helper.make_node("Transpose", [f"l{i}_v4d"], [f"l{i}_vh"], perm=[0, 2, 1, 3]))

        for tag, src_t, dst_t in (("q", f"l{i}_qh", f"l{i}_q_rot"), ("k", f"l{i}_kh", f"l{i}_k_rot")):
            a, b = f"l{i}_{tag}_a", f"l{i}_{tag}_b"
            nodes.append(helper.make_node("Split", [src_t, "const_rope_split"], [a, b], axis=-1))
            nodes.append(helper.make_node("Mul", [a, "rope_cos"], [f"l{i}_{tag}_ac"]))
            nodes.append(helper.make_node("Mul", [b, "rope_sin"], [f"l{i}_{tag}_bs"]))
            nodes.append(helper.make_node("Sub", [f"l{i}_{tag}_ac", f"l{i}_{tag}_bs"], [f"l{i}_{tag}_r1"]))
            nodes.append(helper.make_node("Mul", [b, "rope_cos"], [f"l{i}_{tag}_bc"]))
            nodes.append(helper.make_node("Mul", [a, "rope_sin"], [f"l{i}_{tag}_as"]))
            nodes.append(helper.make_node("Add", [f"l{i}_{tag}_bc", f"l{i}_{tag}_as"], [f"l{i}_{tag}_r2"]))
            nodes.append(helper.make_node("Concat", [f"l{i}_{tag}_r1", f"l{i}_{tag}_r2"], [dst_t], axis=-1))

        nodes.append(helper.make_node("Concat", [pk_in, f"l{i}_k_rot"], [pk_out], axis=2))
        nodes.append(helper.make_node("Concat", [pv_in, f"l{i}_vh"], [pv_out], axis=2))

        if n_rep > 1:
            nodes.append(helper.make_node("Unsqueeze", [pk_out, "const_axis2"], [f"l{i}_k_unsq"]))
            nodes.append(helper.make_node("Tile", [f"l{i}_k_unsq", "const_kv_tile"], [f"l{i}_k_tile"]))
            nodes.append(helper.make_node("Reshape", [f"l{i}_k_tile", "shape_kv_rep"], [f"l{i}_k_rep"]))
            nodes.append(helper.make_node("Unsqueeze", [pv_out, "const_axis2"], [f"l{i}_v_unsq"]))
            nodes.append(helper.make_node("Tile", [f"l{i}_v_unsq", "const_kv_tile"], [f"l{i}_v_tile"]))
            nodes.append(helper.make_node("Reshape", [f"l{i}_v_tile", "shape_kv_rep"], [f"l{i}_v_rep"]))
            k_attn, v_attn = f"l{i}_k_rep", f"l{i}_v_rep"
        else:
            k_attn, v_attn = pk_out, pv_out

        if i == 0:
            nodes.append(helper.make_node("Shape", [pk_out], ["k_shape_0"]))
            nodes.append(helper.make_node("Gather", ["k_shape_0", "const_axis2"], ["total_s_1d"], axis=0))
            nodes.append(helper.make_node("Squeeze", ["total_s_1d", "const_zero_i64"], ["total_s_scalar"]))
            nodes.append(helper.make_node("Range", ["const_zero_s", "total_s_scalar", "const_one_s"], ["k_pos_1d"]))
            nodes.append(helper.make_node("Reshape", ["k_pos_1d", "shape_key_pos"], ["k_pos_4d"]))
            nodes.append(helper.make_node("Greater", ["k_pos_4d", "q_pos_4d"], ["causal_mask_bool"]))
            nodes.append(helper.make_node("Where", ["causal_mask_bool", "const_neg_inf", "const_zero_f32"], ["causal_mask_f32"]))

        nodes.append(helper.make_node("Transpose", [k_attn], [f"l{i}_kt"], perm=[0, 1, 3, 2]))
        nodes.append(helper.make_node("MatMul", [f"l{i}_q_rot", f"l{i}_kt"], [f"l{i}_qk"]))
        nodes.append(helper.make_node("Mul", [f"l{i}_qk", "const_inv_sqrt_d"], [f"l{i}_qk_sc"]))
        nodes.append(helper.make_node("Add", [f"l{i}_qk_sc", "causal_mask_f32"], [f"l{i}_qk_m"]))
        nodes.append(helper.make_node("Softmax", [f"l{i}_qk_m"], [f"l{i}_probs"], axis=-1))
        nodes.append(helper.make_node("MatMul", [f"l{i}_probs", v_attn], [f"l{i}_ctx4d"]))
        nodes.append(helper.make_node("Transpose", [f"l{i}_ctx4d"], [f"l{i}_ctx_t"], perm=[0, 2, 1, 3]))
        nodes.append(helper.make_node("Reshape", [f"l{i}_ctx_t", "shape_attn_3d"], [f"l{i}_attn_out"]))

        # 2. Island 2: O_proj -> rescale * alpha2 + FP32 residual Add
        u2, alpha2 = _add_per_token_unit_norm(nodes, f"l{i}_attn_out", f"l{i}_u2")
        o_u = f"l{i}_o_u"
        nodes.append(
            helper.make_node(
                LITENPU_CUSTOM_OP_NAME,
                [u2],
                [o_u],
                name=f"layer_{i:02d}_o",
                domain=LITENPU_CUSTOM_OP_DOMAIN,
                **_npu_attrs("o", "o_m1", "o_m32", pkg_rel_paths[i]),
            )
        )
        value_infos.append(helper.make_tensor_value_info(o_u, TensorProto.FLOAT, ["B", "S", cfg.hidden_size]))
        o_sc = f"l{i}_o_sc"
        nodes.append(helper.make_node("Mul", [o_u, alpha2], [o_sc]))
        if store.has(f"{pfx}.self_attn.o_proj.bias"):
            ob = f"l{i}_o_b"
            inits.append(numpy_helper.from_array(store.get_f32(f"{pfx}.self_attn.o_proj.bias"), ob))
            nodes.append(helper.make_node("Add", [o_sc, ob], [f"l{i}_o_b_out"]))
            o_sc = f"l{i}_o_b_out"
        h1 = f"l{i}_h1"
        nodes.append(helper.make_node("Add", [h_cur, o_sc], [h1]))

        # 3. Host RMSNorm2 (SmoothQuant post_smooth folded) -> Island 3: Gate + Up -> FP32 SwiGLU
        rms2_w = store.get_f32(f"{pfx}.post_attention_layernorm.weight") / calibs[i].post_smooth
        hr2 = _add_rmsnorm_opset17(nodes, inits, h1, rms2_w, cfg.rms_norm_eps, f"l{i}_rms2")
        u3, alpha3 = _add_per_token_unit_norm(nodes, hr2, f"l{i}_u3")
        gu, uu = f"l{i}_gate_u", f"l{i}_up_u"
        nodes.append(
            helper.make_node(
                LITENPU_CUSTOM_OP_NAME,
                [u3],
                [gu, uu],
                name=f"layer_{i:02d}_gate_up",
                domain=LITENPU_CUSTOM_OP_DOMAIN,
                **_npu_attrs("gate_up", "gate_up_m1", "gate_up_m32", pkg_rel_paths[i]),
            )
        )
        value_infos.extend([
            helper.make_tensor_value_info(gu, TensorProto.FLOAT, ["B", "S", ffn_dim]),
            helper.make_tensor_value_info(uu, TensorProto.FLOAT, ["B", "S", ffn_dim]),
        ])
        nodes.append(helper.make_node("Mul", [gu, alpha3], [f"l{i}_gate"]))
        nodes.append(helper.make_node("Mul", [uu, alpha3], [f"l{i}_up"]))
        nodes.append(helper.make_node("Sigmoid", [f"l{i}_gate"], [f"l{i}_gate_sig"]))
        nodes.append(helper.make_node("Mul", [f"l{i}_gate", f"l{i}_gate_sig"], [f"l{i}_gate_silu"]))
        nodes.append(helper.make_node("Mul", [f"l{i}_gate_silu", f"l{i}_up"], [f"l{i}_swiglu"]))

        # 4. Island 4: Down_proj -> rescale * alpha4 + FP32 residual Add
        u4, alpha4 = _add_per_token_unit_norm(nodes, f"l{i}_swiglu", f"l{i}_u4")
        dn_u = f"l{i}_down_u"
        nodes.append(
            helper.make_node(
                LITENPU_CUSTOM_OP_NAME,
                [u4],
                [dn_u],
                name=f"layer_{i:02d}_down",
                domain=LITENPU_CUSTOM_OP_DOMAIN,
                **_npu_attrs("down", "down_m1", "down_m32", pkg_rel_paths[i]),
            )
        )
        value_infos.append(helper.make_tensor_value_info(dn_u, TensorProto.FLOAT, ["B", "S", cfg.hidden_size]))
        nodes.append(helper.make_node("Mul", [dn_u, alpha4], [f"l{i}_down_sc"]))
        h_next = f"h_{i + 1}"
        nodes.append(helper.make_node("Add", [h1, f"l{i}_down_sc"], [h_next]))
        h_cur = h_next

    # Final RMSNorm + LM Head
    final_norm_w = store.get_f32("model.norm.weight")
    h_norm = _add_rmsnorm_opset17(nodes, inits, h_cur, final_norm_w, cfg.rms_norm_eps, "final_norm")

    if lm_head_dtype == "w4":
        if lm_head_pkg is None or not isinstance(lm_head_pkg.get("attrs"), dict):
            raise ValueError("lm_head_dtype='w4' requires a compiled LM head NPU package.")
        if lm_head_out_scale is None:
            raise ValueError("lm_head_dtype='w4' requires a calibrated LM head output scale.")
        u_lm, alpha_lm = _add_per_token_unit_norm(nodes, h_norm, "lm_head_u")
        lm_npu_yu = "lm_head_yu"
        nodes.append(
            helper.make_node(
                LITENPU_CUSTOM_OP_NAME,
                [u_lm],
                [lm_npu_yu],
                name="lm_head",
                domain=LITENPU_CUSTOM_OP_DOMAIN,
                **lm_head_pkg["attrs"],
            )
        )
        value_infos.append(helper.make_tensor_value_info(lm_npu_yu, TensorProto.FLOAT, ["B", "S", cfg.vocab_size]))
        nodes.append(helper.make_node("Mul", [lm_npu_yu, alpha_lm], ["logits"]))
        opsets = [
            helper.make_opsetid("", 17),
            helper.make_opsetid(LITENPU_CUSTOM_OP_DOMAIN, 1),
        ]
    else:
        if not cfg.tie_word_embeddings and store.has("lm_head.weight"):
            lm_w = store.get_f32("lm_head.weight")
        else:
            lm_w = embed_f32
        inits.append(numpy_helper.from_array(lm_w.T.astype(np.float16), "lm_head_wt_f16"))
        nodes.append(helper.make_node("Cast", ["lm_head_wt_f16"], ["lm_head_wt_f32"], to=TensorProto.FLOAT))
        nodes.append(helper.make_node("MatMul", [h_norm, "lm_head_wt_f32"], ["logits"], name="lm_head_fp16"))
        opsets = [
            helper.make_opsetid("", 17),
            helper.make_opsetid(LITENPU_CUSTOM_OP_DOMAIN, 1),
        ]

    graph = helper.make_graph(
        nodes,
        "litenpu_stateful_llm",
        inputs,
        outputs,
        initializer=inits,
        value_info=value_infos,
    )
    return helper.make_model(graph, opset_imports=opsets, ir_version=8)


# --------------------------------------------------------------------------- #
# End-to-End Export Driver                                                    #
# --------------------------------------------------------------------------- #

def export_llm_bundle(
    model_dir: Path,
    hw_cfg: HardwareConfig,
    out_dir: Path,
    *,
    prefill_m: int = 32,
    block_size: int = 32,
    smooth_alpha: float = 0.5,
    max_layers: int | None = None,
    max_seq_len: int = 2048,
    lm_head_dtype: str = "fp16",
    workers: int = 4,
    repo_id: str | None = None,
    parallel_profile: str | None = None,
    num_cores: int | None = None,
    hw_dir: Path | str | None = None,
    policy_path: Path | str | None = None,
) -> dict[str, Any]:
    """Export a HuggingFace safetensors LLM directory into a LiteNPU ORT bundle."""
    t0 = time.monotonic()
    model_dir = Path(model_dir)
    out_dir = Path(out_dir)
    pkgs_dir = out_dir / "pkgs"
    pkgs_dir.mkdir(parents=True, exist_ok=True)

    cfg_raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    cfg = LlmConfig.from_hf_dict(cfg_raw, max_layers=max_layers)
    par_prof = resolve_parallel_profile(
        parallel_profile,
        model=make_llm_policy_signal_model(),
        hw_config=hw_cfg,
        num_cores=num_cores,
        hw_dir=hw_dir,
        policy_path=policy_path,
    )
    eff_cores = par_prof.num_cores
    shard_target = par_prof.tensor_shard_max_shards if par_prof.tensor_shard_enabled else 1

    print(
        f"[export] model={repo_id or model_dir.name} layers={cfg.num_hidden_layers} "
        f"D={cfg.hidden_size} FFN={cfg.intermediate_size} H={cfg.num_attention_heads}/{cfg.num_key_value_heads} "
        f"V={cfg.vocab_size} prefill_m={prefill_m} parallel={par_prof.name} (cores={eff_cores}, max_shards={shard_target})",
        flush=True,
    )

    lm_head_compiled: dict[str, Any] | None = None
    lm_head_manifest: dict[str, Any] | None = None
    lm_head_out_scale: float | None = None

    with SafeTensorsStore(model_dir) as store:
        t_cal0 = time.monotonic()
        calibs = calibrate_llm_layers(
            store,
            cfg,
            model_dir,
            smooth_alpha=smooth_alpha,
            block_size=block_size,
            calibrate_lm_head=(lm_head_dtype == "w4"),
        )
        t_cal = time.monotonic() - t_cal0
        print(f"[export] Per-token SmoothQuant calibration done in {t_cal:.1f}s", flush=True)

        pkg_rel_paths: list[dict[str, Any]] = []
        layer_stats: list[dict[str, Any]] = []
        total_vram_1x = 0
        total_hw_steps = 0
        sharded_island_count = 0

        n_workers = max(1, int(workers))
        pool = ProcessPoolExecutor(max_workers=n_workers) if n_workers > 1 else None
        try:
            for i in range(cfg.num_hidden_layers):
                pfx = f"model.layers.{i}"
                sm1 = calibs[i].pre_smooth
                sm2 = calibs[i].post_smooth
                sc = calibs[i].out_scales

                wq = store.get_f32(f"{pfx}.self_attn.q_proj.weight") * sm1[None, :]
                wk = store.get_f32(f"{pfx}.self_attn.k_proj.weight") * sm1[None, :]
                wv = store.get_f32(f"{pfx}.self_attn.v_proj.weight") * sm1[None, :]
                wo = store.get_f32(f"{pfx}.self_attn.o_proj.weight")
                wgate = store.get_f32(f"{pfx}.mlp.gate_proj.weight") * sm2[None, :]
                wup = store.get_f32(f"{pfx}.mlp.up_proj.weight") * sm2[None, :]
                wdown = store.get_f32(f"{pfx}.mlp.down_proj.weight")

                island_specs = [
                    ("qkv", cfg.hidden_size, [("q", wq, sc["q"]), ("k", wk, sc["k"]), ("v", wv, sc["v"])]),
                    ("o", int(wo.shape[1]), [("o", wo, sc["o"])]),
                    ("gate_up", cfg.hidden_size, [("gate", wgate, sc["gate"]), ("up", wup, sc["up"])]),
                    ("down", cfg.intermediate_size, [("down", wdown, sc["down"])]),
                ]

                layer_rel: dict[str, Any] = {}
                layer_batch: list[tuple[str, str, int, list[Any]]] = []
                for iname, in_d, projs in island_specs:
                    projs_packed = []
                    for o_name, w_nk, osc in projs:
                        n_d, k_d = int(w_nk.shape[0]), int(w_nk.shape[1])
                        bp, scales, zp = quantize_w4_group_asym(w_nk, block_size=block_size)
                        projs_packed.append((o_name, bp, scales, zp, n_d, k_d, int(block_size), float(osc)))
                    layer_batch.append((iname, f"layer_{i:02d}_{iname}", in_d, projs_packed))

                compiled_islands = compile_planned_w4_islands_batch(
                    layer_batch,
                    pkgs_dir=pkgs_dir,
                    hw_cfg=hw_cfg,
                    par_prof=par_prof,
                    prefill_m=prefill_m,
                    pool=pool,
                )

                m1_stats: dict[str, dict[str, int]] = {}
                layer_shards_meta: dict[str, list[dict[str, Any]]] = {}
                for rec_i in compiled_islands:
                    iname = str(rec_i["key"])
                    layer_rel[f"{iname}_attrs"] = rec_i["attrs"]
                    if rec_i["num_shards"] == 1:
                        layer_rel[f"{iname}_m1"] = rec_i["m1_file"]
                        layer_rel[f"{iname}_m32"] = rec_i["prefill_file"]
                    else:
                        sharded_island_count += 1
                        layer_shards_meta[iname] = rec_i["shards_manifest"]
                    m1_stats[iname] = rec_i["m1_stats"]
                    total_vram_1x += int(rec_i["vram_1x_bytes"])
                    total_hw_steps += int(rec_i["steps"])

                pkg_rel_paths.append(layer_rel)
                layer_rec: dict[str, Any] = {
                    "layer": i,
                    "islands_m1": m1_stats,
                    "out_scales": sc,
                }
                if layer_shards_meta:
                    layer_rec["islands_shards"] = layer_shards_meta
                layer_stats.append(layer_rec)
                if (i + 1) % 6 == 0 or (i + 1) == cfg.num_hidden_layers:
                    print(
                        f"  [export] compiled layer {i + 1}/{cfg.num_hidden_layers} "
                        f"(sharded={sharded_island_count}, cumulative 1x weight VRAM = {total_vram_1x / (1024 * 1024):.1f} MiB)",
                        flush=True,
                    )

            if lm_head_dtype == "w4":
                lm_head_out_scale = calibs[-1].lm_head_out_scale if calibs else None
                if lm_head_out_scale is None:
                    raise RuntimeError("LM head W4 calibration did not produce an output scale.")
                if not cfg.tie_word_embeddings and store.has("lm_head.weight"):
                    lm_w = store.get_f32("lm_head.weight")
                else:
                    lm_w = store.get_f32("model.embed_tokens.weight")
                lm_b, lm_s, lm_z = quantize_w4_group_asym(lm_w, block_size=block_size)
                lm_projs_packed = [(
                    "o0",
                    lm_b,
                    lm_s,
                    lm_z,
                    int(cfg.vocab_size),
                    int(cfg.hidden_size),
                    int(block_size),
                    float(lm_head_out_scale),
                )]
                compiled_lm = compile_planned_w4_islands_batch(
                    [("lm_head", "lm_head", int(cfg.hidden_size), lm_projs_packed)],
                    pkgs_dir=pkgs_dir,
                    hw_cfg=hw_cfg,
                    par_prof=par_prof,
                    prefill_m=prefill_m,
                    pool=pool,
                )[0]
                lm_head_compiled = {
                    "attrs": compiled_lm["attrs"],
                    "m1_file": compiled_lm["m1_file"],
                    "prefill_file": compiled_lm["prefill_file"],
                    "num_shards": int(compiled_lm["num_shards"]),
                    "shards_manifest": compiled_lm["shards_manifest"],
                    "m1_stats": compiled_lm["m1_stats"],
                }
                total_vram_1x += int(compiled_lm["vram_1x_bytes"])
                total_hw_steps += int(compiled_lm["steps"])
                if int(compiled_lm["num_shards"]) > 1:
                    sharded_island_count += 1
                lm_head_manifest = {
                    "name": "lm_head",
                    "num_shards": int(compiled_lm["num_shards"]),
                    "m1_pkg": compiled_lm["m1_file"] if int(compiled_lm["num_shards"]) == 1 else "",
                    "prefill_pkg": compiled_lm["prefill_file"] if int(compiled_lm["num_shards"]) == 1 else "",
                    "in_dim": int(cfg.hidden_size),
                    "outputs": [{
                        "name": "o0",
                        "out_dim": int(cfg.vocab_size),
                        "out_scale": float(lm_head_out_scale),
                        "block_size": int(block_size),
                    }],
                    "m1_stats": compiled_lm["m1_stats"],
                }
                if int(compiled_lm["num_shards"]) > 1:
                    lm_head_manifest["shards"] = compiled_lm["shards_manifest"]
                del lm_w, lm_b, lm_s, lm_z, lm_projs_packed
                print(
                    f"  [export] compiled lm_head NPU island "
                    f"(shards={lm_head_manifest['num_shards']}, out_scale={lm_head_out_scale:.6g})",
                    flush=True,
                )
        finally:
            if pool is not None:
                pool.shutdown(wait=True)

        top_model = build_stateful_llm_onnx(
            store,
            cfg,
            calibs,
            pkg_rel_paths,
            max_seq_len=max_seq_len,
            lm_head_dtype=lm_head_dtype,
            block_size=block_size,
            lm_head_pkg=lm_head_compiled,
            lm_head_out_scale=lm_head_out_scale,
        )

    onnx_path = out_dir / "model.onnx"
    ext_data = out_dir / "model.onnx.data"
    if ext_data.exists():
        ext_data.unlink()
    onnx.save_model(
        top_model,
        str(onnx_path),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="model.onnx.data",
        size_threshold=4096,
    )

    for fname in ("tokenizer.json", "tokenizer_config.json", "generation_config.json", "config.json", "special_tokens_map.json"):
        src = model_dir / fname
        if src.is_file():
            (out_dir / fname).write_bytes(src.read_bytes())

    eff_max_seq_len = min(int(cfg.max_position_embeddings), int(max_seq_len))
    genai_cfg = build_genai_config_dict(onnx_path, asdict(cfg), max_seq_len=eff_max_seq_len)
    (out_dir / "genai_config.json").write_text(json.dumps(genai_cfg, indent=2), encoding="utf-8")

    manifest: dict[str, Any] = {
        "schema_version": 2,
        "architecture": "per_token_dynamic_w4a8_4island",
        "repo_id": repo_id or model_dir.name,
        "llm_config": asdict(cfg),
        "max_seq_len": eff_max_seq_len,
        "prefill_m": int(prefill_m),
        "block_size": int(block_size),
        "smooth_alpha": float(smooth_alpha),
        "lm_head_dtype": lm_head_dtype,
        "lm_head_offloaded": bool(lm_head_manifest is not None),
        "parallel_profile": par_prof.name,
        "target_cores": int(eff_cores),
        "sharded_islands": int(sharded_island_count),
        "hw_geometry": {
            "tile_m": hw_cfg.tile_m,
            "tile_n": hw_cfg.tile_n,
            "tile_k": hw_cfg.tile_k,
            "simd_k": hw_cfg.simd_k,
            "lanes_n": hw_cfg.lanes_n,
            "dma_bus_width": hw_cfg.dma_bus_width,
            "onchip_arena_bytes": hw_cfg.onchip_arena_bytes,
            "feature_mask": int(hw_cfg.feature_mask),
        },
        "total_hw_steps": int(total_hw_steps),
        "total_cpu_fallback_steps": 0,
        "estimated_vram_1x_bytes": int(total_vram_1x),
        "onnx_proto_bytes": onnx_path.stat().st_size,
        "onnx_external_data_bytes": ext_data.stat().st_size if ext_data.is_file() else 0,
        "export_elapsed_s": round(time.monotonic() - t0, 2),
        "layers": layer_stats,
    }
    if lm_head_manifest is not None:
        manifest["lm_head_island"] = lm_head_manifest
    (out_dir / "llm_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[export] DONE in {manifest['export_elapsed_s']:.1f}s -> {out_dir} "
        f"(model.onnx={manifest['onnx_proto_bytes'] / 1024:.1f} KiB, "
        f"1x_vram={total_vram_1x / (1024 * 1024):.1f} MiB, hw_steps={total_hw_steps}, cpu_fb=0)",
        flush=True,
    )
    return manifest


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export HuggingFace LLM (safetensors or existing ONNX) to LiteNPU W4A8 bundle.")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--hf-repo", type=str, help="HuggingFace/ModelScope repo id (downloaded via HF_ENDPOINT).")
    src.add_argument("--model-dir", type=Path, help="Local directory with config.json + model.safetensors.")
    src.add_argument("--onnx-model", type=Path, help="Local pre-exported ONNX LLM `.onnx` file to rewrite & compile.")
    p.add_argument(
        "--onnx-subpath",
        type=str,
        default=None,
        help="When paired with --hf-repo, download & rewrite this ONNX subpath (e.g. onnx/model_q4.onnx) instead of safetensors.",
    )
    p.add_argument("--hw-dir", type=Path, required=True, help="Hardware build directory containing csr.csv / hw_manifest.json.")
    p.add_argument("--out-dir", type=Path, default=None, help="Output bundle directory (defaults under build/llm_models/).")
    p.add_argument("--tokenizer-dir", type=Path, default=None, help="Optional tokenizer/config dir when using --onnx-model.")
    p.add_argument("--hf-endpoint", type=str, default=None, help="Model hub URL (default: $HF_ENDPOINT or https://modelscope.cn/models).")
    p.add_argument("--prefill-m", type=int, default=32, help="Prefill strip token count M (default: 32; 1 disables prefill sibling).")
    p.add_argument("--block-size", type=int, default=32, help="W4A8 group size (default: 32).")
    p.add_argument("--smooth-alpha", type=float, default=0.5, help="SmoothQuant migration alpha in [0, 1] (default: 0.5).")
    p.add_argument(
        "--lm-head-dtype",
        choices=("fp16", "w4", "keep"),
        default=None,
        help=(
            "LM head mode: fp16/w4 for safetensors (default: fp16; w4 compiles a pure-HW W4A8 NPU "
            "`lm_head` island with calibrated per-token unit output scaling), keep/w4 for ONNX rewrite "
            "(default: keep; w4 offloads dense or existing MatMulNBits LM head to NPU)."
        ),
    )
    p.add_argument("--max-layers", type=int, default=None, help="Optional layer cap for fast smoke tests.")
    p.add_argument("--max-seq-len", type=int, default=2048, help="Max precomputed RoPE sequence length.")
    p.add_argument(
        "--parallel-profile",
        choices=("auto", "serial", "llm_decoder"),
        default=None,
        help="Multi-core parallel policy profile from spec/parallel_policy.json (default: policy default_profile).",
    )
    p.add_argument(
        "--num-cores",
        type=int,
        default=None,
        help="Override target core count for sharding (default: auto-detected from --hw-dir csr.csv).",
    )
    p.add_argument("--workers", type=int, default=4, help="Parallel island compile workers (default: 4).")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    hw_cfg = load_hw_config_from_dir(args.hw_dir)

    if args.onnx_model is not None or args.onnx_subpath is not None:
        from litenpu.demo.app_common.llm.rewrite_onnx_llm_litenpu import (
            download_hf_onnx_llm,
            rewrite_onnx_llm_bundle,
        )

        lm_mode = "w4" if args.lm_head_dtype == "w4" else "keep"
        if args.onnx_model is not None:
            onnx_path = args.onnx_model
            out_dir = args.out_dir or (Path(get_build_dir()) / "llm_models" / f"{onnx_path.stem}_litenpu" / "bundle")
            tok_dir = args.tokenizer_dir
        else:
            assert args.hf_repo is not None
            slug = args.hf_repo.replace("/", "__") + "-ONNX"
            base_dir = Path(get_build_dir()) / "llm_models" / slug
            onnx_path = download_hf_onnx_llm(
                args.hf_repo, base_dir / "src", onnx_subpath=args.onnx_subpath, hf_endpoint=args.hf_endpoint
            )
            out_dir = args.out_dir or (base_dir / "bundle")
            tok_dir = args.tokenizer_dir or (base_dir / "src")
        rewrite_onnx_llm_bundle(
            onnx_path=onnx_path,
            hw_cfg=hw_cfg,
            out_dir=out_dir,
            prefill_m=args.prefill_m,
            block_size=args.block_size,
            lm_head_dtype=lm_mode,
            tokenizer_dir=tok_dir,
            workers=args.workers,
            repo_id=args.hf_repo,
            parallel_profile=args.parallel_profile,
            num_cores=args.num_cores,
            hw_dir=args.hw_dir,
        )
        return 0

    if args.hf_repo:
        slug = args.hf_repo.replace("/", "__")
        base_dir = Path(get_build_dir()) / "llm_models" / slug
        model_dir = download_hf_model(args.hf_repo, base_dir / "hf", hf_endpoint=args.hf_endpoint)
        out_dir = args.out_dir or (base_dir / "bundle")
    else:
        model_dir = args.model_dir
        out_dir = args.out_dir or (Path(get_build_dir()) / "llm_models" / model_dir.name / "bundle")

    export_llm_bundle(
        model_dir=model_dir,
        hw_cfg=hw_cfg,
        out_dir=out_dir,
        prefill_m=args.prefill_m,
        block_size=args.block_size,
        smooth_alpha=args.smooth_alpha,
        max_layers=args.max_layers,
        max_seq_len=args.max_seq_len,
        lm_head_dtype="w4" if args.lm_head_dtype == "w4" else "fp16",
        workers=args.workers,
        repo_id=args.hf_repo,
        parallel_profile=args.parallel_profile,
        num_cores=args.num_cores,
        hw_dir=args.hw_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
