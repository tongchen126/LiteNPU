#!/usr/bin/env python3
#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Rewrite & Compile Pre-Exported ONNX LLMs into LiteNPU W4A8 + ORT Bundles.

Accepts off-the-shelf ONNX LLMs (`optimum`, `onnx-community`, `transformers.js`,
`onnxruntime-genai`: `model_q4.onnx`, `model_q4f16.onnx`, `model_fp16.onnx`,
`model.onnx`, single-file or multi-shard `.onnx_data*`) and converts them into
a hardware-ready LiteNPU bundle (`model.onnx` + `model.onnx.data` +
`pkgs/*.pkg.bin` + `llm_manifest.json`) in one command:

  * Preserves all host ORT fused kernels (`com.microsoft::GroupQueryAttention`,
    `SkipSimplifiedLayerNormalization`, `RotaryEmbedding`, embeddings, LM head)
    intact.
  * Detects decoder linear projections (`com.microsoft::MatMulNBits`, dense
    `MatMul` / `Gemm`), preserving exact 4-bit weights (`B`, `scales`,
    `zero_points`) with zero re-quantization loss whenever `block_size` is
    natively supported (`16, 32, 64, 128`).
  * Automatically fuses sibling projections sharing the same activation tensor
    (e.g. `gate_proj` + `up_proj`, or unfused `q_proj` + `k_proj` + `v_proj`)
    into a single multi-output `LiteNPUSubgraph` island (`{M=1, M=prefill_m}`
    sibling packages sharing `1x` VRAM BOs).
  * Runs streaming-safe ORT activation tap calibration to compute exact
    1-homogeneous per-token unit output scales (`x @ W^T = alpha * ((x/alpha) @ W^T)`),
    handling both `FLOAT` and `FLOAT16`/`BFLOAT16` activations, inline biases,
    and ONNX opsets `13..21+`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, external_data_helper, helper, numpy_helper
import onnxruntime as ort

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

from litenpu.adapters.onnxruntime.ep_partitioner import (
    LITENPU_CUSTOM_OP_DOMAIN,
    LITENPU_CUSTOM_OP_NAME,
)
from litenpu.adapters.parallel_policy import resolve_parallel_profile
from litenpu.common import (
    HardwareConfig,
    LOWBIT_GROUP_SIZES,
    get_build_dir,
    load_hw_config_from_dir,
)
from litenpu.demo.app_common.llm.llm_common import (
    CALIBRATION_PROMPTS,
    DEFAULT_HF_ENDPOINT,
    LlmConfig,
    UNIT_INPUT_SCALE,
    build_genai_config_dict,
    compile_planned_w4_islands_batch,
    dequant_w4_group_asym,
    download_hub_file,
    pack_ort_u4_zero_points,
    quantize_w4_group_asym,
)


_DEFAULT_ONNX_SUBPATH_CANDIDATES: tuple[str, ...] = (
    "onnx/model_q4.onnx",
    "onnx/model_q4f16.onnx",
    "onnx/model_fp16.onnx",
    "onnx/model.onnx",
    "model.onnx",
)

_ORT_TYPE_TO_PROTO: dict[str, int] = {
    "tensor(float)": TensorProto.FLOAT,
    "tensor(float16)": TensorProto.FLOAT16,
    "tensor(bfloat16)": TensorProto.BFLOAT16,
    "tensor(double)": TensorProto.DOUBLE,
    "tensor(int64)": TensorProto.INT64,
    "tensor(int32)": TensorProto.INT32,
    "tensor(bool)": TensorProto.BOOL,
}

_ORT_TYPE_TO_NP: dict[str, Any] = {
    "tensor(float)": np.float32,
    "tensor(float16)": np.float16,
    "tensor(double)": np.float64,
    "tensor(int64)": np.int64,
    "tensor(int32)": np.int32,
    "tensor(bool)": np.bool_,
}


# --------------------------------------------------------------------------- #
# Hub Downloader for Pre-Exported Online ONNX LLMs                            #
# --------------------------------------------------------------------------- #

def download_hf_onnx_llm(
    repo_id: str,
    dest_dir: Path,
    onnx_subpath: str | None = None,
    hf_endpoint: str | None = None,
) -> Path:
    """Download a pre-exported ONNX LLM (`.onnx`, external `.onnx_data*`, tokenizer/config)."""
    base = (hf_endpoint or os.environ.get("HF_ENDPOINT") or DEFAULT_HF_ENDPOINT).rstrip("/")
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    rev = "master" if "modelscope" in base.lower() else "main"

    def _url(rel_path: str) -> str:
        return f"{base}/{repo_id}/resolve/{rev}/{rel_path.lstrip('/')}"

    meta_files = (
        "config.json",
        "genai_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
        "special_tokens_map.json",
    )
    for mf in meta_files:
        download_hub_file(_url(mf), dest_dir / mf, optional=True)

    chosen_subpath: str | None = None
    if onnx_subpath:
        sub = onnx_subpath.lstrip("/")
        dst = dest_dir / sub
        download_hub_file(_url(sub), dst, optional=False)
        chosen_subpath = sub
    else:
        for cand in _DEFAULT_ONNX_SUBPATH_CANDIDATES:
            dst = dest_dir / cand
            if download_hub_file(_url(cand), dst, optional=True):
                chosen_subpath = cand
                break
        if chosen_subpath is None:
            raise FileNotFoundError(
                f"No ONNX LLM found in '{repo_id}' under {_DEFAULT_ONNX_SUBPATH_CANDIDATES}; "
                f"pass --onnx-subpath explicitly."
            )

    local_onnx = dest_dir / chosen_subpath
    sub_dir_rel = str(Path(chosen_subpath).parent)
    if sub_dir_rel not in ("", "."):
        for mf in meta_files:
            if not (dest_dir / mf).is_file():
                download_hub_file(_url(f"{sub_dir_rel}/{mf}"), local_onnx.parent / mf, optional=True)

    # Inspect protobuf external_data references and fetch every referenced shard.
    m_meta = onnx.load(str(local_onnx), load_external_data=False)
    ext_locs: list[str] = []
    seen_locs: set[str] = set()
    for init in m_meta.graph.initializer:
        if init.data_location == TensorProto.EXTERNAL:
            for kv in init.external_data:
                if kv.key == "location" and kv.value and kv.value not in seen_locs:
                    seen_locs.add(kv.value)
                    ext_locs.append(kv.value)

    for loc in ext_locs:
        rel_ext = f"{sub_dir_rel}/{loc}" if sub_dir_rel not in ("", ".") else loc
        download_hub_file(_url(rel_ext), local_onnx.parent / loc, optional=False)

    return local_onnx


# --------------------------------------------------------------------------- #
# Tensor Loading & Linear Projection Discovery                                #
# --------------------------------------------------------------------------- #

def _load_init_array(tp: onnx.TensorProto, base_dir: Path) -> np.ndarray:
    """Decode one `TensorProto` initializer (handling external data and BF16)."""
    cp = onnx.TensorProto()
    cp.CopyFrom(tp)
    if cp.data_location == TensorProto.EXTERNAL:
        external_data_helper.load_external_data_for_tensor(cp, str(base_dir))
    if cp.data_type == TensorProto.BFLOAT16:
        if cp.raw_data:
            u16 = np.frombuffer(cp.raw_data, dtype=np.uint16).reshape(list(cp.dims))
        else:
            u16 = np.asarray(cp.int32_data, dtype=np.uint16).reshape(list(cp.dims))
        return (u16.astype(np.uint32) << 16).view(np.float32)
    return np.asarray(numpy_helper.to_array(cp))


def _get_int_attr(node: onnx.NodeProto, name: str, default: int = 0) -> int:
    for a in node.attribute:
        if a.name == name:
            return int(a.i)
    return int(default)


def _get_float_attr(node: onnx.NodeProto, name: str, default: float = 1.0) -> float:
    for a in node.attribute:
        if a.name == name:
            return float(a.f)
    return float(default)


def _get_ints_attr(node: onnx.NodeProto, name: str) -> list[int] | None:
    for a in node.attribute:
        if a.name == name:
            return [int(v) for v in a.ints]
    return None


@dataclass
class _LinearCandidate:
    node_idx: int
    node_name: str
    op_type: str
    x_in: str
    y_out: str
    k_dim: int
    n_dim: int
    block_size: int
    # Either native MatMulNBits inputs OR dense weight initializer chain
    is_nbits: bool
    nbits_b_name: str | None = None
    nbits_s_name: str | None = None
    nbits_z_name: str | None = None
    dense_w_init: str | None = None
    dense_ops: tuple[tuple[str, Any], ...] = ()
    dense_trans_b: bool = False
    bias_name: str | None = None
    bias_f32: np.ndarray | None = None
    helper_node_indices: tuple[int, ...] = ()


def _trace_const_bias_1d(
    tensor_name: str,
    n_dim: int,
    init_map: dict[str, onnx.TensorProto],
    prod_map: dict[str, tuple[int, onnx.NodeProto]],
    base_dir: Path,
) -> tuple[np.ndarray, tuple[int, ...]] | None:
    """Trace a 1D constant bias through 0..2 `Cast`/`Reshape`/`Squeeze` nodes to an initializer."""
    helpers: list[int] = []
    cur = tensor_name
    for _ in range(3):
        if cur in init_map:
            arr = _load_init_array(init_map[cur], base_dir).astype(np.float32)
            if arr.size != int(n_dim):
                return None
            return np.ascontiguousarray(arr.reshape(int(n_dim)), dtype=np.float32), tuple(helpers)
        prod = prod_map.get(cur)
        if prod is None:
            return None
        p_idx, p_node = prod
        if p_node.op_type in ("Cast", "Reshape", "Squeeze") and len(p_node.input) >= 1:
            helpers.append(p_idx)
            cur = p_node.input[0]
        else:
            return None
    return None


def _trace_const_weight(
    tensor_name: str,
    init_map: dict[str, onnx.TensorProto],
    prod_map: dict[str, tuple[int, onnx.NodeProto]],
) -> tuple[str, tuple[tuple[str, Any], ...], tuple[int, ...]] | None:
    """Trace a weight tensor back through 0..2 constant `Cast`/`Transpose` nodes to an initializer."""
    ops: list[tuple[str, Any]] = []
    helpers: list[int] = []
    cur = tensor_name
    for _ in range(3):
        if cur in init_map:
            ops.reverse()
            return cur, tuple(ops), tuple(helpers)
        prod = prod_map.get(cur)
        if prod is None:
            return None
        p_idx, p_node = prod
        if p_node.op_type == "Cast" and len(p_node.input) == 1:
            ops.append(("Cast", _get_int_attr(p_node, "to", TensorProto.FLOAT)))
            helpers.append(p_idx)
            cur = p_node.input[0]
        elif p_node.op_type == "Transpose" and len(p_node.input) == 1:
            ops.append(("Transpose", _get_ints_attr(p_node, "perm")))
            helpers.append(p_idx)
            cur = p_node.input[0]
        else:
            return None
    return None


def _eval_dense_weight_nk(
    cand: _LinearCandidate,
    init_map: dict[str, onnx.TensorProto],
    base_dir: Path,
) -> np.ndarray:
    """Materialize a dense `MatMul`/`Gemm` static weight as contiguous float32 `[N, K]`."""
    assert cand.dense_w_init is not None
    arr = _load_init_array(init_map[cand.dense_w_init], base_dir).astype(np.float32)
    for op_name, arg in cand.dense_ops:
        if op_name == "Transpose":
            arr = np.transpose(arr, axes=arg) if arg is not None else arr.T
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D weight for '{cand.node_name}', got shape {arr.shape}.")
    return np.ascontiguousarray(arr if cand.dense_trans_b else arr.T, dtype=np.float32)


def _extract_prepacked_w4(
    cand: _LinearCandidate,
    init_map: dict[str, onnx.TensorProto],
    base_dir: Path,
    default_block_size: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, int]:
    """Return `(b_pack_u8, scales_f32, zp_or_None, block_size)` for one candidate node."""
    if cand.is_nbits:
        assert cand.nbits_b_name is not None and cand.nbits_s_name is not None
        b_arr = np.asarray(_load_init_array(init_map[cand.nbits_b_name], base_dir), dtype=np.uint8)
        s_arr = _load_init_array(init_map[cand.nbits_s_name], base_dir).astype(np.float32)
        z_arr: np.ndarray | None = None
        if cand.nbits_z_name is not None:
            z_raw = _load_init_array(init_map[cand.nbits_z_name], base_dir)
            if np.issubdtype(z_raw.dtype, np.floating):
                z_arr = np.clip(np.round(z_raw), 0.0, 15.0).astype(np.uint8)
            else:
                z_arr = np.asarray(z_raw, dtype=np.uint8)

        if cand.block_size in LOWBIT_GROUP_SIZES and cand.k_dim % cand.block_size == 0:
            # ORT's symmetric MatMulNBitsQuantizer emits negative scales on ~50% of blocks
            # (`s < 0`, `zp = 8`). Convert strictly zero-loss to non-negative hardware scales via:
            #   (q - z) * s == ((15 - q) - (15 - z)) * (-s)
            n_blocks = cand.k_dim // cand.block_size
            if np.any(s_arr < 0.0):
                b_3d = b_arr.reshape(cand.n_dim, n_blocks, cand.block_size // 2).copy()
                s_2d = s_arr.reshape(cand.n_dim, n_blocks).copy()
                if z_arr is None:
                    zp_2d = np.full((cand.n_dim, n_blocks), 8, dtype=np.uint8)
                elif z_arr.size == cand.n_dim * ((n_blocks + 1) // 2):
                    zp_p = z_arr.reshape(cand.n_dim, (n_blocks + 1) // 2)
                    lo = (zp_p & 0x0F).astype(np.uint8)
                    hi = ((zp_p >> 4) & 0x0F).astype(np.uint8)
                    zp_2d = np.stack([lo, hi], axis=-1).reshape(cand.n_dim, -1)[:, :n_blocks].copy()
                else:
                    zp_2d = z_arr.reshape(cand.n_dim, n_blocks).astype(np.uint8).copy()
                neg_mask = s_2d < 0.0
                b_3d[neg_mask] = (~b_3d[neg_mask]) & 0xFF
                zp_2d[neg_mask] = (15 - zp_2d[neg_mask]).astype(np.uint8)
                s_2d[neg_mask] = -s_2d[neg_mask]
                return b_3d, s_2d.reshape(-1), zp_2d.reshape(-1), cand.block_size
            return b_arr, s_arr, z_arr, cand.block_size

        # Re-quantize unsupported block_size (e.g. 256) into hardware-native group size.
        n_blocks = (cand.k_dim + cand.block_size - 1) // cand.block_size
        if z_arr is None:
            zp_unp = np.full((cand.n_dim * n_blocks,), 8, dtype=np.uint8)
        elif z_arr.size == cand.n_dim * ((n_blocks + 1) // 2):
            zp_2d = z_arr.reshape(cand.n_dim, (n_blocks + 1) // 2)
            lo = (zp_2d & 0x0F).astype(np.uint8)
            hi = ((zp_2d >> 4) & 0x0F).astype(np.uint8)
            zp_unp = np.stack([lo, hi], axis=-1).reshape(cand.n_dim, -1)[:, :n_blocks].reshape(-1)
        else:
            zp_unp = z_arr.reshape(cand.n_dim * n_blocks).astype(np.uint8)
        w_nk = dequant_w4_group_asym(b_arr, s_arr, zp_unp, cand.n_dim, cand.k_dim, cand.block_size)
        bp, sc, zp = quantize_w4_group_asym(w_nk, block_size=default_block_size)
        return bp, sc, zp, default_block_size

    w_nk = _eval_dense_weight_nk(cand, init_map, base_dir)
    bp, sc, zp = quantize_w4_group_asym(w_nk, block_size=default_block_size)
    return bp, sc, zp, default_block_size


def _find_lm_head_output_names(graph: onnx.GraphProto) -> set[str]:
    """Identify tensor names that directly produce the model's vocabulary `logits` output."""
    prod_map = {out: nd for nd in graph.node for out in nd.output if out}
    names: set[str] = set()
    for out in graph.output:
        if out.name == "logits" or (
            out.type.HasField("tensor_type")
            and len(out.type.tensor_type.shape.dim) == 3
            and out.type.tensor_type.shape.dim[-1].dim_value >= 1024
        ):
            cur = out.name
            names.add(cur)
            for _ in range(3):
                nd = prod_map.get(cur)
                if nd is not None and nd.op_type in ("Cast", "Add") and len(nd.input) >= 1:
                    cur = nd.input[0]
                    names.add(cur)
                else:
                    break
    return names


def _discover_linear_candidates(
    graph: onnx.GraphProto,
    init_map: dict[str, onnx.TensorProto],
    base_dir: Path,
    *,
    max_offload_out_features: int = 65536,
    default_block_size: int = 32,
) -> tuple[list[_LinearCandidate], _LinearCandidate | None]:
    """Find all eligible decoder linear projections plus an optional dense LM head candidate."""
    prod_map = {out: (idx, nd) for idx, nd in enumerate(graph.node) for out in nd.output if out}
    lm_head_outs = _find_lm_head_output_names(graph)
    decoder_cands: list[_LinearCandidate] = []
    dense_lm_head: _LinearCandidate | None = None

    for idx, nd in enumerate(graph.node):
        if not nd.input or not nd.output:
            continue
        x_in = nd.input[0]
        y_out = nd.output[0]
        if x_in in init_map:
            continue

        cand: _LinearCandidate | None = None
        if nd.op_type == "MatMulNBits" and len(nd.input) >= 3:
            bits = _get_int_attr(nd, "bits", 4)
            k_dim = _get_int_attr(nd, "K", 0)
            n_dim = _get_int_attr(nd, "N", 0)
            bs = _get_int_attr(nd, "block_size", 32)
            b_name, s_name = nd.input[1], nd.input[2]
            if bits != 4 or b_name not in init_map or s_name not in init_map:
                continue
            if k_dim < 32 or n_dim < 16:
                continue
            if bs in LOWBIT_GROUP_SIZES:
                if k_dim % bs != 0:
                    continue
            elif k_dim % default_block_size != 0:
                continue
            z_name = nd.input[3] if (len(nd.input) > 3 and nd.input[3]) else None
            if z_name is not None and z_name not in init_map:
                continue
            g_idx_name = nd.input[4] if (len(nd.input) > 4 and nd.input[4]) else None
            if g_idx_name is not None:
                if g_idx_name not in init_map:
                    continue
                g_arr = _load_init_array(init_map[g_idx_name], base_dir).reshape(-1)[:k_dim]
                if not np.array_equal(g_arr, np.arange(k_dim, dtype=g_arr.dtype) // bs):
                    continue
            bias_name = nd.input[5] if (len(nd.input) > 5 and nd.input[5]) else None
            cand = _LinearCandidate(
                node_idx=idx,
                node_name=nd.name or f"nbits_{idx}",
                op_type="MatMulNBits",
                x_in=x_in,
                y_out=y_out,
                k_dim=k_dim,
                n_dim=n_dim,
                block_size=bs,
                is_nbits=True,
                nbits_b_name=b_name,
                nbits_s_name=s_name,
                nbits_z_name=z_name,
                bias_name=bias_name,
            )

        elif nd.op_type in ("MatMul", "Gemm") and len(nd.input) >= 2:
            if nd.op_type == "Gemm":
                if (
                    _get_int_attr(nd, "transA", 0) != 0
                    or abs(_get_float_attr(nd, "alpha", 1.0) - 1.0) > 1e-6
                    or abs(_get_float_attr(nd, "beta", 1.0) - 1.0) > 1e-6
                ):
                    continue
            traced = _trace_const_weight(nd.input[1], init_map, prod_map)
            if traced is None:
                continue
            w_init, w_ops, helper_idxs = traced
            dims = list(init_map[w_init].dims)
            if len(dims) != 2:
                continue
            # Infer effective [rows, cols] after any Transpose ops in w_ops.
            r_dim, c_dim = int(dims[0]), int(dims[1])
            for op_name, perm in w_ops:
                if op_name == "Transpose":
                    if perm is None or list(perm) == [1, 0]:
                        r_dim, c_dim = c_dim, r_dim
            trans_b = (nd.op_type == "Gemm" and _get_int_attr(nd, "transB", 0) != 0)
            n_dim, k_dim = (r_dim, c_dim) if trans_b else (c_dim, r_dim)
            if k_dim < 32 or n_dim < 16 or (k_dim % default_block_size) != 0:
                continue
            bias_name = nd.input[2] if (nd.op_type == "Gemm" and len(nd.input) > 2 and nd.input[2]) else None
            cand = _LinearCandidate(
                node_idx=idx,
                node_name=nd.name or f"{nd.op_type.lower()}_{idx}",
                op_type=nd.op_type,
                x_in=x_in,
                y_out=y_out,
                k_dim=k_dim,
                n_dim=n_dim,
                block_size=default_block_size,
                is_nbits=False,
                dense_w_init=w_init,
                dense_ops=w_ops,
                dense_trans_b=trans_b,
                bias_name=bias_name,
                helper_node_indices=helper_idxs,
            )

        if cand is None:
            continue
        is_lm_head = (y_out in lm_head_outs) or (cand.n_dim >= max_offload_out_features)
        if is_lm_head:
            if not cand.is_nbits and y_out in lm_head_outs:
                dense_lm_head = cand
            continue
        if cand.bias_name is not None:
            traced_b = _trace_const_bias_1d(cand.bias_name, cand.n_dim, init_map, prod_map, base_dir)
            if traced_b is None:
                # Skip dynamic / non-constant biases that cannot be safely subtracted or hoisted.
                continue
            cand.bias_f32 = traced_b[0]
        decoder_cands.append(cand)

    return decoder_cands, dense_lm_head


# --------------------------------------------------------------------------- #
# Streaming-Safe ORT Tap Calibration & Metadata Inference                     #
# --------------------------------------------------------------------------- #

def _find_meta_file(search_dirs: list[Path], filename: str) -> Path | None:
    for d in search_dirs:
        p = d / filename
        if p.is_file():
            return p
    return None


def _infer_llm_config(
    graph: onnx.GraphProto,
    search_dirs: list[Path],
) -> LlmConfig:
    """Build `LlmConfig` from `config.json`, `genai_config.json`, or ONNX IO tensor shapes."""
    cfg_p = _find_meta_file(search_dirs, "config.json")
    if cfg_p is not None:
        raw = json.loads(cfg_p.read_text(encoding="utf-8"))
        if "hidden_size" in raw and "num_hidden_layers" in raw:
            return LlmConfig.from_hf_dict(raw)

    genai_p = _find_meta_file(search_dirs, "genai_config.json")
    if genai_p is not None:
        raw_g = json.loads(genai_p.read_text(encoding="utf-8"))
        mcfg = raw_g.get("model", {})
        dec = mcfg.get("decoder", {})
        if "hidden_size" in mcfg and "num_hidden_layers" in dec:
            raw_eos = mcfg.get("eos_token_id", 2)
            eos_t = tuple(int(x) for x in raw_eos) if isinstance(raw_eos, list) else (int(raw_eos),)
            n_heads = int(dec.get("num_attention_heads", 1))
            n_kv = int(dec.get("num_key_value_heads", n_heads))
            h_dim = int(dec.get("head_size", int(mcfg["hidden_size"]) // max(n_heads, 1)))
            return LlmConfig(
                model_type=str(mcfg.get("type", "onnx_llm")),
                hidden_size=int(mcfg["hidden_size"]),
                intermediate_size=int(mcfg.get("intermediate_size", int(mcfg["hidden_size"]) * 4)),
                num_hidden_layers=int(dec["num_hidden_layers"]),
                num_attention_heads=n_heads,
                num_key_value_heads=n_kv,
                head_dim=h_dim,
                vocab_size=int(mcfg.get("vocab_size", 32000)),
                rms_norm_eps=1e-6,
                rope_theta=10000.0,
                max_position_embeddings=int(mcfg.get("context_length", 4096)),
                tie_word_embeddings=False,
                bos_token_id=int(mcfg["bos_token_id"]) if mcfg.get("bos_token_id") is not None else None,
                eos_token_ids=eos_t,
            )

    # Pure ONNX fallback: infer KV geometry & vocab_size directly from graph IO.
    kv_keys = [
        inp for inp in graph.input
        if ("past_key" in inp.name or (inp.name.startswith("past") and inp.name.endswith(".key")))
    ]
    n_layers = max(1, len(kv_keys))
    n_kv, head_dim = 1, 64
    if kv_keys and kv_keys[0].type.HasField("tensor_type"):
        dims = kv_keys[0].type.tensor_type.shape.dim
        if len(dims) == 4:
            if dims[1].dim_value > 0:
                n_kv = int(dims[1].dim_value)
            if dims[3].dim_value > 0:
                head_dim = int(dims[3].dim_value)
    vocab = 32000
    for out in graph.output:
        if out.name == "logits" and out.type.HasField("tensor_type"):
            dims = out.type.tensor_type.shape.dim
            if len(dims) == 3 and dims[-1].dim_value > 0:
                vocab = int(dims[-1].dim_value)
                break
    hidden = n_kv * head_dim
    return LlmConfig(
        model_type="onnx_llm",
        hidden_size=hidden,
        intermediate_size=hidden * 4,
        num_hidden_layers=n_layers,
        num_attention_heads=n_kv,
        num_key_value_heads=n_kv,
        head_dim=head_dim,
        vocab_size=vocab,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        max_position_embeddings=4096,
        tie_word_embeddings=False,
        bos_token_id=1,
        eos_token_ids=(2,),
    )


def _calibrate_via_ort_taps(
    model_proto: onnx.ModelProto,
    onnx_path: Path,
    out_dir: Path,
    candidates: list[_LinearCandidate],
    init_map: dict[str, onnx.TensorProto],
    llm_cfg: LlmConfig,
    search_dirs: list[Path],
    *,
    max_calib_prompts: int = 6,
    max_calib_tokens: int = 64,
    extra_tap_names: list[str] | None = None,
) -> tuple[dict[str, float], dict[str, int]]:
    """Tap every target linear input/output in ORT to measure unit-input output scales & dtypes."""
    tap_proto = onnx.ModelProto()
    tap_proto.CopyFrom(model_proto)
    existing_outs = {o.name for o in tap_proto.graph.output}
    tap_names: list[str] = []
    seen_taps: set[str] = set()
    for c in candidates:
        for tn in (c.x_in, c.y_out):
            if tn not in existing_outs and tn not in seen_taps:
                tap_proto.graph.output.append(onnx.ValueInfoProto(name=tn))
                seen_taps.add(tn)
                tap_names.append(tn)
    for tn in (extra_tap_names or ()):
        if tn and tn not in existing_outs and tn not in seen_taps:
            tap_proto.graph.output.append(onnx.ValueInfoProto(name=tn))
            seen_taps.add(tn)
            tap_names.append(tn)

    # Load inline biases (direct initializers or Cast/Reshape/Squeeze-wrapped constant biases).
    bias_arrays: dict[str, np.ndarray] = {}
    for c in candidates:
        if c.bias_f32 is not None:
            bias_arrays[c.y_out] = c.bias_f32.reshape(1, -1)
        elif c.bias_name is not None and c.bias_name in init_map:
            bias_arrays[c.y_out] = _load_init_array(init_map[c.bias_name], onnx_path.parent).astype(np.float32).reshape(1, -1)

    tmp_dir: Path | None = None
    tap_file: Path | None = None
    try:
        # Prefer placing the tiny tap proto directly beside the source `.onnx` so ORT's
        # external-data containment check passes with zero copies/symlinks on multi-GB models.
        cand_tap = onnx_path.parent / f".litenpu_calib_tap_{os.getpid()}.onnx"
        try:
            onnx.save_model(tap_proto, str(cand_tap), save_as_external_data=False)
            tap_file = cand_tap
        except OSError:
            tmp_dir = out_dir / f"_calib_tmp_{os.getpid()}"
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)
            tmp_dir.mkdir(parents=True, exist_ok=True)
            for entry in onnx_path.parent.iterdir():
                if entry.is_file() and entry.name != "tap.onnx":
                    dst_e = tmp_dir / entry.name
                    try:
                        os.link(entry, dst_e)
                    except OSError:
                        shutil.copy2(entry, dst_e)
            tap_file = tmp_dir / "tap.onnx"
            onnx.save_model(tap_proto, str(tap_file), save_as_external_data=False)

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        sess_cal = ort.InferenceSession(str(tap_file), sess_options=so, providers=["CPUExecutionProvider"])

        out_meta = sess_cal.get_outputs()
        out_idx = {o.name: i for i, o in enumerate(out_meta)}
        elem_types: dict[str, int] = {}
        for o in out_meta:
            if o.type in _ORT_TYPE_TO_PROTO:
                elem_types[o.name] = _ORT_TYPE_TO_PROTO[o.type]

        # Build prompt token ID lists.
        tok_path = _find_meta_file(search_dirs, "tokenizer.json")
        prompt_seqs: list[list[int]] = []
        if tok_path is not None:
            try:
                from tokenizers import Tokenizer  # type: ignore

                tok = Tokenizer.from_file(str(tok_path))
                if hasattr(tok, "compile") and not hasattr(tok, "encode"):
                    tok = tok.compile()
                for pr in CALIBRATION_PROMPTS[:max_calib_prompts]:
                    ids = [int(t) for t in tok.encode(pr).ids[:max_calib_tokens]]
                    if ids:
                        prompt_seqs.append(ids)
            except Exception:
                prompt_seqs = []
        if not prompt_seqs:
            rng = np.random.default_rng(1234)
            hi_tok = max(8, min(int(llm_cfg.vocab_size), 4096))
            for _ in range(min(4, max_calib_prompts)):
                prompt_seqs.append([int(x) for x in rng.integers(1, hi_tok, size=32)])

        # Accumulate streaming max(|yu|) and per-prompt p99.95(|yu|) to bound host RAM.
        ymax_map: dict[str, float] = {c.y_out: 0.0 for c in candidates}
        p9995_map: dict[str, float] = {c.y_out: 0.0 for c in candidates}
        sess_inputs = sess_cal.get_inputs()

        for ids in prompt_seqs:
            seq_len = len(ids)
            feeds: dict[str, np.ndarray] = {}
            for inp in sess_inputs:
                np_dt = _ORT_TYPE_TO_NP.get(inp.type, np.float32)
                nm = inp.name
                if nm == "input_ids":
                    feeds[nm] = np.asarray([ids], dtype=np_dt)
                elif nm == "attention_mask":
                    feeds[nm] = np.ones((1, seq_len), dtype=np_dt)
                elif nm == "position_ids":
                    feeds[nm] = np.arange(seq_len, dtype=np_dt).reshape(1, seq_len)
                elif nm == "cache_position":
                    feeds[nm] = np.arange(seq_len, dtype=np_dt)
                elif nm == "use_cache_branch":
                    feeds[nm] = np.asarray([False], dtype=np.bool_)
                elif "past" in nm:
                    shp = inp.shape
                    n_kv = int(shp[1]) if (len(shp) >= 2 and isinstance(shp[1], int) and shp[1] > 0) else llm_cfg.num_key_value_heads
                    h_d = int(shp[3]) if (len(shp) >= 4 and isinstance(shp[3], int) and shp[3] > 0) else llm_cfg.head_dim
                    feeds[nm] = np.zeros((1, n_kv, 0, h_d), dtype=np_dt)
                else:
                    raise ValueError(f"Unsupported calibration graph input '{nm}' ({inp.type}, shape={inp.shape}).")

            vals = sess_cal.run(None, feeds)
            for c in candidates:
                x_val = vals[out_idx[c.x_in]].astype(np.float32).reshape(-1, c.k_dim)
                y_val = vals[out_idx[c.y_out]].astype(np.float32).reshape(-1, c.n_dim)
                if c.y_out in bias_arrays:
                    y_val = y_val - bias_arrays[c.y_out]
                alpha = np.max(np.abs(x_val), axis=-1, keepdims=True) + np.float32(1e-6)
                yu_abs = np.abs(y_val / alpha)
                cur_max = float(np.max(yu_abs)) if yu_abs.size else 0.0
                cur_p99 = float(np.percentile(yu_abs, 99.95)) if yu_abs.size else 0.0
                if cur_max > ymax_map[c.y_out]:
                    ymax_map[c.y_out] = cur_max
                if cur_p99 > p9995_map[c.y_out]:
                    p9995_map[c.y_out] = cur_p99

        del sess_cal
    finally:
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        elif tap_file is not None:
            tap_file.unlink(missing_ok=True)

    out_scales: dict[str, float] = {}
    for c in candidates:
        ymax = ymax_map[c.y_out]
        p99 = p9995_map[c.y_out]
        clip_v = min(ymax, max(p99 * 1.15, ymax * 0.85))
        out_scales[c.y_out] = max(clip_v / 127.0, 1e-6)
    return out_scales, elem_types


# --------------------------------------------------------------------------- #
# Unused Initializer & Dead Constant-Helper Garbage Collection                #
# --------------------------------------------------------------------------- #

def _collect_subgraph_inputs(graph: onnx.GraphProto) -> set[str]:
    used: set[str] = set()
    for nd in graph.node:
        for inp in nd.input:
            if inp:
                used.add(inp)
        for attr in nd.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                used.update(_collect_subgraph_inputs(attr.g))
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for sg in attr.graphs:
                    used.update(_collect_subgraph_inputs(sg))
    return used


def _prune_dead_const_nodes_and_inits(graph: onnx.GraphProto) -> tuple[int, int]:
    """Iteratively remove dead constant `Cast`/`Transpose`/`Reshape`/`Squeeze` helpers & unused inits."""
    out_names = {o.name for o in graph.output if o.name}
    removed_nodes = 0
    while True:
        const_names = {t.name for t in graph.initializer}
        for nd in graph.node:
            if (
                nd.op_type in ("Cast", "Transpose", "Reshape", "Squeeze")
                and len(nd.input) >= 1
                and all((inp in const_names) for inp in nd.input if inp)
            ):
                for o in nd.output:
                    if o:
                        const_names.add(o)
        used_inputs = _collect_subgraph_inputs(graph)
        keep_nodes: list[onnx.NodeProto] = []
        dropped_any = False
        for nd in graph.node:
            if (
                nd.op_type in ("Cast", "Transpose", "Reshape", "Squeeze")
                and len(nd.input) >= 1
                and all((inp in const_names) for inp in nd.input if inp)
                and all((o not in used_inputs and o not in out_names) for o in nd.output if o)
            ):
                dropped_any = True
                removed_nodes += 1
                continue
            keep_nodes.append(nd)
        if not dropped_any:
            break
        graph.ClearField("node")
        graph.node.extend(keep_nodes)

    used_final = _collect_subgraph_inputs(graph) | out_names
    kept_inits = [t for t in graph.initializer if t.name in used_final]
    removed_inits = len(graph.initializer) - len(kept_inits)
    graph.ClearField("initializer")
    graph.initializer.extend(kept_inits)
    return removed_nodes, removed_inits


# --------------------------------------------------------------------------- #
# End-to-End ONNX LLM Rewrite & Compile Driver                                #
# --------------------------------------------------------------------------- #

def rewrite_onnx_llm_bundle(
    onnx_path: Path,
    hw_cfg: HardwareConfig,
    out_dir: Path,
    *,
    prefill_m: int = 32,
    block_size: int = 32,
    lm_head_dtype: str = "keep",
    max_offload_out_features: int = 65536,
    max_calib_prompts: int = 6,
    tokenizer_dir: Path | None = None,
    workers: int = 4,
    repo_id: str | None = None,
    parallel_profile: str = "auto",
    num_cores: int | None = None,
    hw_dir: Path | str | None = None,
    policy_path: Path | str | None = None,
) -> dict[str, Any]:
    """Rewrite an existing ONNX LLM into a LiteNPU W4A8 + ORT bundle."""
    t0 = time.monotonic()
    onnx_path = Path(onnx_path)
    out_dir = Path(out_dir)
    pkgs_dir = out_dir / "pkgs"
    pkgs_dir.mkdir(parents=True, exist_ok=True)

    search_dirs: list[Path] = []
    if tokenizer_dir is not None:
        search_dirs.append(Path(tokenizer_dir))
    search_dirs.extend([onnx_path.parent, onnx_path.parent.parent])

    model_proto = onnx.load(str(onnx_path), load_external_data=False)
    init_map = {t.name: t for t in model_proto.graph.initializer}
    llm_cfg = _infer_llm_config(model_proto.graph, search_dirs)
    par_prof = resolve_parallel_profile(
        parallel_profile,
        model=model_proto,
        hw_config=hw_cfg,
        num_cores=num_cores,
        hw_dir=hw_dir,
        policy_path=policy_path,
    )
    eff_cores = par_prof.num_cores
    shard_target = par_prof.tensor_shard_max_shards if par_prof.tensor_shard_enabled else 1

    candidates, dense_lm_head = _discover_linear_candidates(
        model_proto.graph,
        init_map,
        onnx_path.parent,
        max_offload_out_features=max_offload_out_features,
        default_block_size=block_size,
    )
    if not candidates:
        raise RuntimeError(
            f"No eligible decoder MatMulNBits/MatMul/Gemm linear projections found in {onnx_path}."
        )

    # Group sibling linear projections sharing the exact same (x_in, K) into one island.
    groups: list[list[_LinearCandidate]] = []
    group_key_to_idx: dict[tuple[str, int], int] = {}
    for c in candidates:
        key = (c.x_in, c.k_dim)
        if key not in group_key_to_idx:
            group_key_to_idx[key] = len(groups)
            groups.append([c])
        else:
            groups[group_key_to_idx[key]].append(c)

    print(
        f"[rewrite] src={onnx_path.name} projections={len(candidates)} fused_islands={len(groups)} "
        f"layers={llm_cfg.num_hidden_layers} prefill_m={prefill_m} "
        f"parallel={par_prof.name} (cores={eff_cores}, max_shards={shard_target})",
        flush=True,
    )

    # 1. Calibrate per-token unit output scales & discover exact runtime tensor element types.
    t_cal0 = time.monotonic()
    extra_taps = [dense_lm_head.x_in] if dense_lm_head is not None else None
    out_scales, elem_types = _calibrate_via_ort_taps(
        model_proto,
        onnx_path,
        out_dir,
        candidates,
        init_map,
        llm_cfg,
        search_dirs,
        max_calib_prompts=max_calib_prompts,
        extra_tap_names=extra_taps,
    )
    print(f"[rewrite] ORT tap calibration done in {time.monotonic() - t_cal0:.1f}s", flush=True)

    # 2. Build & compile {M=1, M=prefill_m} v6 `.pkg.bin` islands (or shards) in parallel.
    island_records: list[dict[str, Any]] = []
    island_attrs_list: list[dict[str, Any]] = []
    total_vram_1x = 0
    total_hw_steps = 0
    sharded_island_count = 0
    n_workers = max(1, int(workers))
    pool = ProcessPoolExecutor(max_workers=n_workers) if n_workers > 1 else None
    try:
        batch_size = max(1, n_workers * 2)
        for b0 in range(0, len(groups), batch_size):
            batch = groups[b0 : b0 + batch_size]
            batch_islands: list[tuple[str, str, int, list[Any]]] = []
            batch_extra: list[tuple[int, str, list[dict[str, Any]], int]] = []
            for offset, grp in enumerate(batch):
                g_idx = b0 + offset
                iname = f"island_{g_idx:03d}"
                in_d = grp[0].k_dim
                projs_packed: list[tuple[str, np.ndarray, np.ndarray, np.ndarray | None, int, int, int, float]] = []
                outs_meta: list[dict[str, Any]] = []
                for j, cand in enumerate(grp):
                    b_pack, scales, zp_opt, eff_bs = _extract_prepacked_w4(
                        cand, init_map, onnx_path.parent, default_block_size=block_size
                    )
                    osc = out_scales[cand.y_out]
                    o_tag = f"o{j}"
                    projs_packed.append((o_tag, b_pack, scales, zp_opt, cand.n_dim, cand.k_dim, eff_bs, osc))
                    outs_meta.append({
                        "name": o_tag,
                        "orig_output": cand.y_out,
                        "orig_node": cand.node_name,
                        "out_dim": cand.n_dim,
                        "out_scale": osc,
                        "block_size": eff_bs,
                    })
                batch_islands.append((iname, iname, in_d, projs_packed))
                batch_extra.append((g_idx, iname, outs_meta, in_d))

            compiled_batch = compile_planned_w4_islands_batch(
                batch_islands,
                pkgs_dir=pkgs_dir,
                hw_cfg=hw_cfg,
                par_prof=par_prof,
                prefill_m=prefill_m,
                pool=pool,
            )
            for (g_idx, iname, outs_meta, in_d), rec_i in zip(batch_extra, compiled_batch):
                total_vram_1x += int(rec_i["vram_1x_bytes"])
                total_hw_steps += int(rec_i["steps"])
                island_attrs_list.append(rec_i["attrs"])
                if rec_i["num_shards"] == 1:
                    island_records.append({
                        "index": g_idx,
                        "name": iname,
                        "num_shards": 1,
                        "m1_pkg": rec_i["m1_file"],
                        "prefill_pkg": rec_i["prefill_file"],
                        "in_dim": in_d,
                        "outputs": outs_meta,
                        "m1_stats": rec_i["m1_stats"],
                    })
                else:
                    sharded_island_count += 1
                    island_records.append({
                        "index": g_idx,
                        "name": iname,
                        "num_shards": int(rec_i["num_shards"]),
                        "m1_pkg": "",
                        "prefill_pkg": "",
                        "in_dim": in_d,
                        "outputs": outs_meta,
                        "shards": rec_i["shards_manifest"],
                        "m1_stats": rec_i["m1_stats"],
                    })
            done_n = min(b0 + len(batch), len(groups))
            if done_n % 24 == 0 or done_n == len(groups):
                print(
                    f"  [rewrite] compiled island {done_n}/{len(groups)} "
                    f"(sharded={sharded_island_count}, cumulative 1x weight VRAM = {total_vram_1x / (1024 * 1024):.1f} MiB)",
                    flush=True,
                )
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    # 3. Rewrite outer ONNX graph: replace grouped linear projections with unit-norm + LiteNPUSubgraph.
    ai_opset = next((int(o.version) for o in model_proto.opset_import if o.domain in ("", "ai.onnx")), 14)
    has_litenpu_opset = any(o.domain == LITENPU_CUSTOM_OP_DOMAIN for o in model_proto.opset_import)
    if not has_litenpu_opset:
        model_proto.opset_import.append(helper.make_opsetid(LITENPU_CUSTOM_OP_DOMAIN, 1))
    model_proto.ir_version = max(int(model_proto.ir_version), 7)

    # Shared scalar/1D constants for per-token normalization.
    existing_init_names = {t.name for t in model_proto.graph.initializer}
    if "__lnpu_norm_eps" not in existing_init_names:
        model_proto.graph.initializer.append(
            numpy_helper.from_array(np.array(1e-6, dtype=np.float32), "__lnpu_norm_eps")
        )
    if ai_opset >= 18 and "__lnpu_rmax_axes" not in existing_init_names:
        model_proto.graph.initializer.append(
            numpy_helper.from_array(np.array([-1], dtype=np.int64), "__lnpu_rmax_axes")
        )

    # Determine symbolic batch/seq dim names from graph inputs for clean value_info entries.
    b_sym: str | int = "batch_size"
    s_sym: str | int = "sequence_length"
    for gi in model_proto.graph.input:
        if gi.name == "input_ids" and gi.type.HasField("tensor_type"):
            dims = gi.type.tensor_type.shape.dim
            if len(dims) >= 2:
                b_sym = dims[0].dim_param or (dims[0].dim_value if dims[0].dim_value > 0 else "batch_size")
                s_sym = dims[1].dim_param or (dims[1].dim_value if dims[1].dim_value > 0 else "sequence_length")
            break

    first_idx_to_group: dict[int, int] = {grp[0].node_idx: g_i for g_i, grp in enumerate(groups)}
    replaced_indices: set[int] = {c.node_idx for grp in groups for c in grp}

    # Optional dense LM head -> W4 MatMulNBits conversion when requested.
    lm_head_replace_idx: int | None = None
    lm_head_nodes: list[onnx.NodeProto] = []
    if lm_head_dtype == "w4" and dense_lm_head is not None:
        w_lm = _eval_dense_weight_nk(dense_lm_head, init_map, onnx_path.parent)
        b_lm, s_lm, z_lm = quantize_w4_group_asym(w_lm, block_size=block_size)
        z_lm_ort = pack_ort_u4_zero_points(z_lm, int(w_lm.shape[0]), int(w_lm.shape[1]) // int(block_size))
        cast_to = next((arg for op_n, arg in reversed(dense_lm_head.dense_ops) if op_n == "Cast"), None)
        fallback_lm_et = (
            int(cast_to)
            if cast_to is not None
            else (init_map[dense_lm_head.dense_w_init].data_type if dense_lm_head.dense_w_init else TensorProto.FLOAT)
        )
        lm_act_et = elem_types.get(dense_lm_head.x_in, fallback_lm_et)
        s_lm_arr = s_lm.astype(np.float16) if lm_act_et == TensorProto.FLOAT16 else s_lm.astype(np.float32)
        model_proto.graph.initializer.extend([
            numpy_helper.from_array(b_lm, "__lnpu_lm_head_B"),
            numpy_helper.from_array(s_lm_arr, "__lnpu_lm_head_S"),
            numpy_helper.from_array(z_lm_ort, "__lnpu_lm_head_Z"),
        ])
        if not any(o.domain == "com.microsoft" for o in model_proto.opset_import):
            model_proto.opset_import.append(helper.make_opsetid("com.microsoft", 1))
        lm_mm_out = "__lnpu_lm_head_mm" if dense_lm_head.bias_name else dense_lm_head.y_out
        lm_head_nodes.append(
            helper.make_node(
                "MatMulNBits",
                [dense_lm_head.x_in, "__lnpu_lm_head_B", "__lnpu_lm_head_S", "__lnpu_lm_head_Z"],
                [lm_mm_out],
                name="__lnpu_lm_head_w4",
                domain="com.microsoft",
                K=int(dense_lm_head.k_dim),
                N=int(dense_lm_head.n_dim),
                bits=4,
                block_size=int(block_size),
            )
        )
        if dense_lm_head.bias_name:
            lm_head_nodes.append(
                helper.make_node("Add", [lm_mm_out, dense_lm_head.bias_name], [dense_lm_head.y_out])
            )
        lm_head_replace_idx = dense_lm_head.node_idx

    new_nodes: list[onnx.NodeProto] = []
    new_value_infos: list[onnx.ValueInfoProto] = []

    for idx, nd in enumerate(model_proto.graph.node):
        if idx == lm_head_replace_idx:
            new_nodes.extend(lm_head_nodes)
            continue
        if idx in first_idx_to_group:
            g_i = first_idx_to_group[idx]
            grp = groups[g_i]
            rec = island_records[g_i]
            pfx = f"__lnpu_{rec['name']}"
            x_in = grp[0].x_in
            x_et = elem_types.get(x_in, TensorProto.FLOAT)

            if x_et != TensorProto.FLOAT:
                x_f32 = f"{pfx}_x_f32"
                new_nodes.append(helper.make_node("Cast", [x_in], [x_f32], to=TensorProto.FLOAT))
            else:
                x_f32 = x_in

            new_nodes.append(helper.make_node("Abs", [x_f32], [f"{pfx}_abs"]))
            if ai_opset >= 18:
                new_nodes.append(
                    helper.make_node("ReduceMax", [f"{pfx}_abs", "__lnpu_rmax_axes"], [f"{pfx}_rmax"], keepdims=1)
                )
            else:
                new_nodes.append(
                    helper.make_node("ReduceMax", [f"{pfx}_abs"], [f"{pfx}_rmax"], axes=[-1], keepdims=1)
                )
            new_nodes.append(helper.make_node("Add", [f"{pfx}_rmax", "__lnpu_norm_eps"], [f"{pfx}_alpha"]))
            new_nodes.append(helper.make_node("Div", [x_f32, f"{pfx}_alpha"], [f"{pfx}_u"]))

            npu_outs = [f"{pfx}_yu_{j}" for j in range(len(grp))]
            new_nodes.append(
                helper.make_node(
                    LITENPU_CUSTOM_OP_NAME,
                    [f"{pfx}_u"],
                    npu_outs,
                    name=rec["name"],
                    domain=LITENPU_CUSTOM_OP_DOMAIN,
                    **island_attrs_list[g_i],
                )
            )

            for j, cand in enumerate(grp):
                new_value_infos.append(
                    helper.make_tensor_value_info(npu_outs[j], TensorProto.FLOAT, [b_sym, s_sym, cand.n_dim])
                )
                y_et = elem_types.get(cand.y_out, x_et)
                need_cast = y_et != TensorProto.FLOAT
                bias_ref = cand.bias_name
                add_in_f32_before_cast = False
                if bias_ref is not None and bias_ref not in init_map:
                    # Materialize Cast/Reshape/Squeeze-wrapped constant bias as an initializer so
                    # fused siblings hoisted to `grp[0].node_idx` stay topologically valid.
                    assert cand.bias_f32 is not None
                    bias_ref = f"{pfx}_b{j}"
                    if y_et == TensorProto.FLOAT16:
                        b_np = cand.bias_f32.astype(np.float16)
                    else:
                        b_np = cand.bias_f32.astype(np.float32)
                        if y_et != TensorProto.FLOAT:
                            add_in_f32_before_cast = True
                    model_proto.graph.initializer.append(numpy_helper.from_array(b_np, bias_ref))

                need_bias = bias_ref is not None
                if not need_cast and not need_bias:
                    new_nodes.append(helper.make_node("Mul", [npu_outs[j], f"{pfx}_alpha"], [cand.y_out]))
                elif need_cast and not need_bias:
                    y_f32 = f"{pfx}_yf32_{j}"
                    new_nodes.append(helper.make_node("Mul", [npu_outs[j], f"{pfx}_alpha"], [y_f32]))
                    new_nodes.append(helper.make_node("Cast", [y_f32], [cand.y_out], to=y_et))
                elif not need_cast and need_bias:
                    y_nb = f"{pfx}_ynb_{j}"
                    new_nodes.append(helper.make_node("Mul", [npu_outs[j], f"{pfx}_alpha"], [y_nb]))
                    new_nodes.append(helper.make_node("Add", [y_nb, bias_ref], [cand.y_out]))
                elif add_in_f32_before_cast:
                    y_f32 = f"{pfx}_yf32_{j}"
                    y_b = f"{pfx}_yb_{j}"
                    new_nodes.append(helper.make_node("Mul", [npu_outs[j], f"{pfx}_alpha"], [y_f32]))
                    new_nodes.append(helper.make_node("Add", [y_f32, bias_ref], [y_b]))
                    new_nodes.append(helper.make_node("Cast", [y_b], [cand.y_out], to=y_et))
                else:
                    y_f32 = f"{pfx}_yf32_{j}"
                    y_cast = f"{pfx}_ycast_{j}"
                    new_nodes.append(helper.make_node("Mul", [npu_outs[j], f"{pfx}_alpha"], [y_f32]))
                    new_nodes.append(helper.make_node("Cast", [y_f32], [y_cast], to=y_et))
                    new_nodes.append(helper.make_node("Add", [y_cast, bias_ref], [cand.y_out]))
            continue

        if idx in replaced_indices:
            continue
        new_nodes.append(nd)

    model_proto.graph.ClearField("node")
    model_proto.graph.node.extend(new_nodes)
    model_proto.graph.value_info.extend(new_value_infos)

    # 4. Garbage-collect offloaded weight initializers & dead constant Cast/Transpose helpers.
    rm_nodes, rm_inits = _prune_dead_const_nodes_and_inits(model_proto.graph)

    # Materialize external data ONLY for the retained host initializers before saving consolidated external file.
    for init in model_proto.graph.initializer:
        if init.data_location == TensorProto.EXTERNAL:
            external_data_helper.load_external_data_for_tensor(init, str(onnx_path.parent))

    out_onnx = out_dir / "model.onnx"
    out_ext = out_dir / "model.onnx.data"
    if out_ext.exists():
        out_ext.unlink()
    onnx.save_model(
        model_proto,
        str(out_onnx),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="model.onnx.data",
        size_threshold=4096,
    )

    for fname in ("tokenizer.json", "tokenizer_config.json", "generation_config.json", "config.json", "special_tokens_map.json"):
        src_f = _find_meta_file(search_dirs, fname)
        if src_f is not None:
            (out_dir / fname).write_bytes(src_f.read_bytes())

    # Emit a portable `genai_config.json` matching `model.onnx` IO for direct `onnxruntime-genai` use.
    src_genai_p = _find_meta_file(search_dirs, "genai_config.json")
    src_genai_cfg = json.loads(src_genai_p.read_text(encoding="utf-8")) if src_genai_p is not None else None
    genai_cfg = build_genai_config_dict(out_onnx, asdict(llm_cfg), existing_genai_cfg=src_genai_cfg)
    (out_dir / "genai_config.json").write_text(json.dumps(genai_cfg, indent=2), encoding="utf-8")

    manifest: dict[str, Any] = {
        "schema_version": 2,
        "architecture": "onnx_llm_rewrite_w4a8",
        "repo_id": repo_id or onnx_path.stem,
        "source_onnx_name": onnx_path.name,
        "llm_config": asdict(llm_cfg),
        "prefill_m": int(prefill_m),
        "block_size": int(block_size),
        "lm_head_dtype": lm_head_dtype,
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
        "total_offloaded_projections": len(candidates),
        "total_fused_islands": len(groups),
        "pruned_helper_nodes": rm_nodes,
        "pruned_initializers": rm_inits,
        "total_hw_steps": int(total_hw_steps),
        "total_cpu_fallback_steps": 0,
        "estimated_vram_1x_bytes": int(total_vram_1x),
        "onnx_proto_bytes": out_onnx.stat().st_size,
        "onnx_external_data_bytes": out_ext.stat().st_size if out_ext.is_file() else 0,
        "export_elapsed_s": round(time.monotonic() - t0, 2),
        "islands": island_records,
    }
    (out_dir / "llm_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[rewrite] DONE in {manifest['export_elapsed_s']:.1f}s -> {out_dir} "
        f"(islands={len(groups)}, pruned_inits={rm_inits}, "
        f"model.onnx={manifest['onnx_proto_bytes'] / 1024:.1f} KiB, "
        f"host_data={manifest['onnx_external_data_bytes'] / (1024 * 1024):.1f} MiB, "
        f"1x_vram={total_vram_1x / (1024 * 1024):.1f} MiB, hw_steps={total_hw_steps}, cpu_fb=0)",
        flush=True,
    )
    return manifest


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Rewrite & compile an existing online/local ONNX LLM into a LiteNPU W4A8 bundle."
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--onnx-model", type=Path, help="Local path to an existing ONNX LLM `.onnx` file.")
    src.add_argument("--hf-repo", type=str, help="Hub repo id containing pre-exported ONNX LLM files.")
    p.add_argument(
        "--onnx-subpath",
        type=str,
        default=None,
        help="Optional ONNX file subpath inside --hf-repo (e.g. onnx/model_q4.onnx or onnx/model_q4f16.onnx).",
    )
    p.add_argument("--hw-dir", type=Path, required=True, help="Hardware build directory containing csr.csv / hw_manifest.json.")
    p.add_argument("--out-dir", type=Path, default=None, help="Output bundle directory (defaults under build/llm_models/).")
    p.add_argument("--tokenizer-dir", type=Path, default=None, help="Optional directory containing tokenizer.json / config.json.")
    p.add_argument("--hf-endpoint", type=str, default=None, help="Model hub URL (default: $HF_ENDPOINT or ModelScope mirror).")
    p.add_argument("--prefill-m", type=int, default=32, help="Prefill strip token count M (default: 32; 1 disables prefill sibling).")
    p.add_argument("--block-size", type=int, default=32, help="Default W4A8 group size when quantizing dense weights (default: 32).")
    p.add_argument(
        "--lm-head-dtype",
        choices=("keep", "w4"),
        default="keep",
        help="Keep existing LM head as-is (`keep`, default) or quantize dense FP16/FP32 LM head to W4 (`w4`).",
    )
    p.add_argument("--max-offload-out-features", type=int, default=65536, help="Exclude projections with N >= limit (LM head guard).")
    p.add_argument("--calib-prompts", type=int, default=6, help="Number of ORT tap calibration prompts (default: 6).")
    p.add_argument(
        "--parallel-profile",
        choices=("auto", "serial", "llm_decoder"),
        default="auto",
        help="Multi-core parallel policy profile from spec/parallel_policy.json (default: auto).",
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
    if args.hf_repo:
        slug = args.hf_repo.replace("/", "__") + "-ONNX"
        base_dir = Path(get_build_dir()) / "llm_models" / slug
        onnx_path = download_hf_onnx_llm(
            args.hf_repo, base_dir / "src", onnx_subpath=args.onnx_subpath, hf_endpoint=args.hf_endpoint
        )
        out_dir = args.out_dir or (base_dir / "bundle")
        tok_dir = args.tokenizer_dir or (base_dir / "src")
    else:
        onnx_path = args.onnx_model
        out_dir = args.out_dir or (Path(get_build_dir()) / "llm_models" / f"{onnx_path.stem}_litenpu" / "bundle")
        tok_dir = args.tokenizer_dir

    rewrite_onnx_llm_bundle(
        onnx_path=onnx_path,
        hw_cfg=hw_cfg,
        out_dir=out_dir,
        prefill_m=args.prefill_m,
        block_size=args.block_size,
        lm_head_dtype=args.lm_head_dtype,
        max_offload_out_features=args.max_offload_out_features,
        max_calib_prompts=args.calib_prompts,
        tokenizer_dir=tok_dir,
        workers=args.workers,
        repo_id=args.hf_repo,
        parallel_profile=args.parallel_profile,
        num_cores=args.num_cores,
        hw_dir=args.hw_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
