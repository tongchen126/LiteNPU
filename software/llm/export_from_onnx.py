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
    `SkipSimplifiedLayerNormalization`, `RotaryEmbedding`, embeddings, LM head
    when `--lm-head-dtype keep`, the default) intact.
  * Detects decoder linear projections (`com.microsoft::MatMulNBits`, dense
    `MatMul` / `Gemm`), preserving exact 4-bit weights (`B`, `scales`,
    `zero_points`) with zero re-quantization loss whenever `block_size` is
    natively supported (`16, 32, 64, 128`).
  * Automatically fuses sibling projections sharing the same activation tensor
    (e.g. `gate_proj` + `up_proj`, or unfused `q_proj` + `k_proj` + `v_proj`)
    into a single multi-output `LiteNPUSubgraph` island (`{M=1, M=prefill_m}`
    sibling packages sharing `1x` VRAM BOs).
  * Under `--lm-head-dtype w4`, compiles the LM head as its own dedicated
    pure-HW W4A8 `LiteNPUSubgraph` island (`lm_head`): dense FP16/FP32 weights
    are quantized, existing `MatMulNBits` LM heads reuse their prepacked 4-bit
    weights with zero re-quantization, and large vocabularies shard along N at
    `tile_n` boundaries via `OUT_MAP_SLICE_AXIS` (`{M=1, M=prefill_m}` packages).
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
from typing import Any, Mapping, Sequence

import numpy as np
import onnx
from onnx import TensorProto, external_data_helper, helper, numpy_helper
import onnxruntime as ort

_LLM_DIR = Path(__file__).resolve().parent
_LITENPU_ROOT = _LLM_DIR.parents[1]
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
from litenpu.adapters.onnxruntime import ep_context as _ep_context
from litenpu.adapters.parallel_policy import resolve_parallel_profile
from litenpu.common import (
    HardwareConfig,
    LOWBIT_GROUP_SIZES,
    get_build_dir,
    load_hw_config_from_dir,
)
from litenpu.compiler.plan_payload import (
    INTERNAL_TILE_BLOCKED_MODES,
    ONCHIP_IO_STAGING_MODES,
    parse_internal_tile_blocked_mode,
    parse_onchip_io_staging_mode,
)
from litenpu.software.llm.common.quant_compile import (
    CALIBRATION_PROMPTS,
    DEFAULT_HF_ENDPOINT,
    SUPPORTED_W4_CALIB_MODES,
    SUPPORTED_W4_SCHEMES,
    UNIT_INPUT_SCALE,
    WRAPPER_FUSION_VERSION,
    compile_planned_w4_islands_batch,
    dequant_w4_group_asym,
    download_hub_file,
    evaluate_w4_quant_accuracy,
    fuse_litenpu_island_wrappers,
    parse_prefill_m_tiers,
    quantize_w4_group_asym,
    quantize_w4_group_calibrated,
    resolve_w4_calib_mode,
    summarize_w4_accuracy_records,
    validate_w4_block_size,
)
from litenpu.software.llm.common.tokenizer import load_hf_tokenizer
from litenpu.software.llm.model.config import LlmConfig, resolve_text_config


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
    "tensor(int16)": np.int16,
    "tensor(uint32)": np.uint32,
    "tensor(uint16)": np.uint16,
    "tensor(uint64)": np.uint64,
    "tensor(int8)": np.int8,
    "tensor(uint8)": np.uint8,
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


def _dequant_nbits_weight_nk(
    b_arr: np.ndarray,
    s_arr: np.ndarray,
    z_arr: np.ndarray | None,
    n_dim: int,
    k_dim: int,
    src_block_size: int,
) -> np.ndarray:
    """Vectorized dequantization of ONNX `MatMulNBits` (`bits=4`) back to float32 `[N, K]`."""
    n_blocks = (k_dim + src_block_size - 1) // src_block_size
    blob_bytes = src_block_size // 2
    if z_arr is None:
        zp_2d = np.full((n_dim, n_blocks), 8, dtype=np.uint8)
    elif z_arr.size == n_dim * ((n_blocks + 1) // 2):
        zp_p = z_arr.reshape(n_dim, (n_blocks + 1) // 2)
        lo = (zp_p & 0x0F).astype(np.uint8)
        hi = ((zp_p >> 4) & 0x0F).astype(np.uint8)
        zp_2d = np.stack([lo, hi], axis=-1).reshape(n_dim, -1)[:, :n_blocks]
    else:
        zp_2d = z_arr.reshape(n_dim, n_blocks).astype(np.uint8)

    k_pad = n_blocks * src_block_size
    if k_pad == k_dim:
        return dequant_w4_group_asym(
            b_arr, s_arr, zp_2d.reshape(-1), n_dim, k_dim, src_block_size
        )
    raw = b_arr.reshape(n_dim, n_blocks * blob_bytes)
    lo_q = (raw & 0x0F).astype(np.float32)
    hi_q = ((raw >> 4) & 0x0F).astype(np.float32)
    q = np.stack([lo_q, hi_q], axis=2).reshape(n_dim, n_blocks, src_block_size)
    sc = s_arr.reshape(n_dim, n_blocks, 1).astype(np.float32)
    zv = zp_2d.reshape(n_dim, n_blocks, 1).astype(np.float32)
    return np.ascontiguousarray(((q - zv) * sc).reshape(n_dim, k_pad)[:, :k_dim], dtype=np.float32)


def _cand_needs_reblock(
    cand: _LinearCandidate,
    target_block_size: int,
    *,
    hw_tile_k: int | None = None,
    reblock_nbits: bool = False,
) -> bool:
    """Return True when a candidate must be (re-)quantized to `target_block_size`."""
    if not cand.is_nbits:
        return True
    src_hw_valid = (
        cand.block_size in LOWBIT_GROUP_SIZES
        and (cand.k_dim % cand.block_size) == 0
        and (
            hw_tile_k is None
            or (cand.block_size >= int(hw_tile_k) and (cand.block_size % int(hw_tile_k)) == 0)
        )
    )
    if not src_hw_valid:
        return True
    if reblock_nbits:
        return True
    return target_block_size != 32 and cand.block_size != target_block_size


def _extract_prepacked_w4(
    cand: _LinearCandidate,
    init_map: dict[str, onnx.TensorProto],
    base_dir: Path,
    default_block_size: int = 32,
    *,
    reblock_nbits: bool = False,
    w4_scheme: str = "asym",
    w4_calib: str = "auto",
    act_rms: np.ndarray | None = None,
    hw_tile_k: int | None = None,
    acc_out: list[dict[str, float]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, int]:
    """Return `(b_pack_u8, scales_f32, zp_or_None, block_size)` for one candidate node."""
    target_bs = validate_w4_block_size(default_block_size)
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

        if not _cand_needs_reblock(
            cand, target_bs, hw_tile_k=hw_tile_k, reblock_nbits=reblock_nbits
        ):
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

        # Vectorized re-block-size quantization (e.g. 32 -> 64/128 or unsupported 256 -> 32/64/128).
        validate_w4_block_size(target_bs, k_dim=cand.k_dim, label=cand.node_name)
        w_nk = _dequant_nbits_weight_nk(
            b_arr, s_arr, z_arr, cand.n_dim, cand.k_dim, cand.block_size
        )
        bp, sc, zp = quantize_w4_group_calibrated(
            w_nk,
            block_size=target_bs,
            scheme=w4_scheme,
            calib=w4_calib,
            act_rms=act_rms,
        )
        if acc_out is not None:
            acc_out.append(evaluate_w4_quant_accuracy(w_nk, bp, sc, zp, target_bs))
        return bp, sc, zp, target_bs

    validate_w4_block_size(target_bs, k_dim=cand.k_dim, label=cand.node_name)
    w_nk = _eval_dense_weight_nk(cand, init_map, base_dir)
    bp, sc, zp = quantize_w4_group_calibrated(
        w_nk,
        block_size=target_bs,
        scheme=w4_scheme,
        calib=w4_calib,
        act_rms=act_rms,
    )
    if acc_out is not None:
        acc_out.append(evaluate_w4_quant_accuracy(w_nk, bp, sc, zp, target_bs))
    return bp, sc, zp, target_bs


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


def _parse_linear_candidate(
    idx: int,
    nd: onnx.NodeProto,
    init_map: dict[str, onnx.TensorProto],
    base_dir: Path,
    prod_map: dict[str, tuple[int, onnx.NodeProto]],
    *,
    default_block_size: int = 32,
) -> _LinearCandidate | None:
    """Parse one `MatMulNBits` / dense `MatMul` / `Gemm` node into a candidate."""
    if not nd.input or not nd.output:
        return None
    x_in = nd.input[0]
    y_out = nd.output[0]
    if x_in in init_map:
        return None

    if nd.op_type == "MatMulNBits" and len(nd.input) >= 3:
        bits = _get_int_attr(nd, "bits", 4)
        k_dim = _get_int_attr(nd, "K", 0)
        n_dim = _get_int_attr(nd, "N", 0)
        bs = _get_int_attr(nd, "block_size", 32)
        b_name, s_name = nd.input[1], nd.input[2]
        if bits != 4 or b_name not in init_map or s_name not in init_map:
            return None
        if k_dim < 32 or n_dim < 16:
            return None
        z_name = nd.input[3] if (len(nd.input) > 3 and nd.input[3]) else None
        if z_name is not None and z_name not in init_map:
            return None
        g_idx_name = nd.input[4] if (len(nd.input) > 4 and nd.input[4]) else None
        if g_idx_name is not None:
            if g_idx_name not in init_map:
                return None
            g_arr = _load_init_array(init_map[g_idx_name], base_dir).reshape(-1)[:k_dim]
            if not np.array_equal(g_arr, np.arange(k_dim, dtype=g_arr.dtype) // bs):
                return None
        bias_name = nd.input[5] if (len(nd.input) > 5 and nd.input[5]) else None
        return _LinearCandidate(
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

    if nd.op_type in ("MatMul", "Gemm") and len(nd.input) >= 2:
        if nd.op_type == "Gemm":
            if (
                _get_int_attr(nd, "transA", 0) != 0
                or abs(_get_float_attr(nd, "alpha", 1.0) - 1.0) > 1e-6
                or abs(_get_float_attr(nd, "beta", 1.0) - 1.0) > 1e-6
            ):
                return None
        traced = _trace_const_weight(nd.input[1], init_map, prod_map)
        if traced is None:
            return None
        w_init, w_ops, helper_idxs = traced
        dims = list(init_map[w_init].dims)
        if len(dims) != 2:
            return None
        # Infer effective [rows, cols] after any Transpose ops in w_ops.
        r_dim, c_dim = int(dims[0]), int(dims[1])
        for op_name, perm in w_ops:
            if op_name == "Transpose":
                if perm is None or list(perm) == [1, 0]:
                    r_dim, c_dim = c_dim, r_dim
        trans_b = (nd.op_type == "Gemm" and _get_int_attr(nd, "transB", 0) != 0)
        n_dim, k_dim = (r_dim, c_dim) if trans_b else (c_dim, r_dim)
        if k_dim < 32 or n_dim < 16:
            return None
        bias_name = nd.input[2] if (nd.op_type == "Gemm" and len(nd.input) > 2 and nd.input[2]) else None
        return _LinearCandidate(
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
    return None


def _scan_linear_candidates(
    graph: onnx.GraphProto,
    init_map: dict[str, onnx.TensorProto],
    base_dir: Path,
    *,
    max_offload_out_features: int = 65536,
    default_block_size: int = 32,
) -> tuple[list[_LinearCandidate], list[_LinearCandidate]]:
    """Find eligible decoder projections and all LM-head linear candidates (dense or MatMulNBits)."""
    prod_map = {out: (idx, nd) for idx, nd in enumerate(graph.node) for out in nd.output if out}
    lm_head_outs = _find_lm_head_output_names(graph)
    decoder_cands: list[_LinearCandidate] = []
    lm_head_cands: list[_LinearCandidate] = []

    for idx, nd in enumerate(graph.node):
        cand = _parse_linear_candidate(
            idx,
            nd,
            init_map,
            base_dir,
            prod_map,
            default_block_size=default_block_size,
        )
        if cand is None:
            continue
        is_lm_head = (cand.y_out in lm_head_outs) or (cand.n_dim >= max_offload_out_features)
        if is_lm_head:
            if cand.y_out in lm_head_outs:
                if cand.bias_name is not None:
                    traced_b = _trace_const_bias_1d(cand.bias_name, cand.n_dim, init_map, prod_map, base_dir)
                    if traced_b is not None:
                        cand.bias_f32 = traced_b[0]
                lm_head_cands.append(cand)
            continue
        if cand.bias_name is not None:
            traced_b = _trace_const_bias_1d(cand.bias_name, cand.n_dim, init_map, prod_map, base_dir)
            if traced_b is None:
                # Skip dynamic / non-constant biases that cannot be safely subtracted or hoisted.
                continue
            cand.bias_f32 = traced_b[0]
        decoder_cands.append(cand)

    return decoder_cands, lm_head_cands


def _discover_linear_candidates(
    graph: onnx.GraphProto,
    init_map: dict[str, onnx.TensorProto],
    base_dir: Path,
    *,
    max_offload_out_features: int = 65536,
    default_block_size: int = 32,
) -> tuple[list[_LinearCandidate], _LinearCandidate | None]:
    """Find all eligible decoder linear projections plus an optional dense LM head candidate."""
    decoder_cands, lm_head_cands = _scan_linear_candidates(
        graph,
        init_map,
        base_dir,
        max_offload_out_features=max_offload_out_features,
        default_block_size=default_block_size,
    )
    dense_lm_head = next((c for c in lm_head_cands if not c.is_nbits), None)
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


def _ort_type_to_np_dtype(ort_type: str, default: Any = np.float32) -> Any:
    """Map an ORT input/output type string to a numpy (or ml_dtypes) dtype."""
    dt = _ORT_TYPE_TO_NP.get(str(ort_type))
    if dt is not None:
        return dt
    if str(ort_type) == "tensor(bfloat16)":
        try:
            import ml_dtypes  # type: ignore

            return ml_dtypes.bfloat16
        except ImportError:
            return np.float16
    return default


def _symbolic_state_dim_size(dim: str) -> int:
    """Resolve one symbolic ONNX dim on a `past`/state input to an initial length."""
    low = str(dim).strip().lower()
    if not low:
        return 1
    if low.isdigit():
        return int(low)
    # Dynamic KV/state length axes start empty; symbolic batch/head axes use 1.
    if low in ("s", "t", "l", "seq", "len", "sl", "ctx"):
        return 0
    if any(hint in low for hint in ("past", "sequence", "seq", "cache", "length", "context")):
        return 0
    return 1


def _initial_state_shape_for_input(
    name: str,
    shape: Any,
    *,
    fallback_n_kv: int = 1,
    fallback_head_dim: int = 64,
) -> list[int]:
    """Derive an initial empty/zero state shape from ONNX `past`/state input metadata.

    Fixed integer dims are preserved (e.g. `past_conv.*` -> `[1, 6144, 3]`,
    `past_recurrent.*` -> `[1, 16, 128, 128]`). Symbolic batch dims map to 1,
    while symbolic dynamic sequence/cache length dims map to 0 (so 4D KV
    inputs become `[1, n_kv, 0, head_dim]`). Missing (`None`) dims fall back to
    KV geometry for 4D `past_key*` inputs and 1 otherwise.
    """
    dims = list(shape or ())
    if not dims:
        return []
    low_name = str(name).lower()
    is_kv_like = len(dims) == 4 and (
        "past_key" in low_name
        or low_name.endswith(".key")
        or low_name.endswith(".value")
        or "k_cache" in low_name
        or "v_cache" in low_name
    )
    out: list[int] = []
    for idx, dim in enumerate(dims):
        if isinstance(dim, (int, np.integer)) and not isinstance(dim, bool):
            out.append(max(0, int(dim)))
        elif isinstance(dim, str) and dim.strip():
            out.append(_symbolic_state_dim_size(dim))
        elif is_kv_like:
            if idx == 1:
                out.append(int(fallback_n_kv))
            elif idx == 2:
                out.append(0)
            elif idx == 3:
                out.append(int(fallback_head_dim))
            else:
                out.append(1)
        else:
            out.append(1)
    return out


def _initial_state_array_for_input(
    inp: Any,
    *,
    fallback_n_kv: int = 1,
    fallback_head_dim: int = 64,
) -> np.ndarray:
    """Create an exact-dtype initial zero state array for one ORT `past`/state input."""
    name = str(getattr(inp, "name", ""))
    shape = _initial_state_shape_for_input(
        name,
        getattr(inp, "shape", None),
        fallback_n_kv=fallback_n_kv,
        fallback_head_dim=fallback_head_dim,
    )
    dtype = _ort_type_to_np_dtype(str(getattr(inp, "type", "tensor(float)")))
    return np.zeros(shape, dtype=dtype)


def _calibration_position_ids_for_input(seq_len: int, inp: Any) -> np.ndarray:
    """Build calibration `position_ids` for rank-2 `[B,S]` or MRoPE rank-3 `[3,B,S]`."""
    dtype = _ort_type_to_np_dtype(str(getattr(inp, "type", "tensor(int64)")), default=np.int64)
    shape = list(getattr(inp, "shape", None) or ())
    pos = np.arange(int(seq_len), dtype=dtype)
    if len(shape) >= 3:
        first = shape[0]
        n_axes = int(first) if isinstance(first, (int, np.integer)) and int(first) > 0 else 3
        # Text calibration repeats identical token positions across all MRoPE axes.
        return np.repeat(pos.reshape(1, 1, -1), n_axes, axis=0)
    if len(shape) == 2:
        return pos.reshape(1, -1)
    if len(shape) == 1:
        return pos
    return pos.reshape(1, -1)


def _calibration_scalar_for_input(value: Any, inp: Any) -> np.ndarray:
    """Build a scalar/rank-matched calibration feed respecting ONNX dtype/shape metadata."""
    dtype = _ort_type_to_np_dtype(str(getattr(inp, "type", "tensor(int64)")), default=np.int64)
    shape = list(getattr(inp, "shape", None) or ())
    if len(shape) == 0:
        return np.asarray(value, dtype=dtype)
    if len(shape) == 1:
        n = int(shape[0]) if isinstance(shape[0], (int, np.integer)) and int(shape[0]) > 0 else 1
        return np.full((n,), value, dtype=dtype)
    dims = [
        int(d) if isinstance(d, (int, np.integer)) and int(d) > 0 else 1
        for d in shape
    ]
    return np.full(dims, value, dtype=dtype)


def _is_state_input_name(name: str) -> bool:
    low = str(name).strip().lower()
    if low in (
        "input_ids",
        "inputs_embeds",
        "attention_mask",
        "position_ids",
        "cache_position",
        "use_cache_branch",
        "num_logits_to_keep",
    ):
        return False
    return (
        "past" in low
        or low.endswith("_state")
        or low.endswith(".state")
        or "conv_state" in low
        or "recurrent_state" in low
        or "ssm_state" in low
    )


def _find_embed_tokens_model(
    search_dirs: list[Path],
    *,
    model_stem: str = "",
) -> Path | None:
    """Locate `embed_tokens*.onnx` in search dirs (directly or under `onnx/`)."""
    candidates: list[Path] = []
    seen: set[Path] = set()
    for d in search_dirs:
        base = Path(d)
        for sub in (base, base / "onnx"):
            if not sub.is_dir():
                continue
            for p in sorted(sub.glob("embed_tokens*.onnx")):
                if not p.is_file():
                    continue
                key = p.resolve()
                if key in seen:
                    continue
                seen.add(key)
                candidates.append(p)
    if not candidates:
        return None
    stem_low = str(model_stem).lower()
    for tag in ("q4f16", "fp16", "q4", "int8", "q8", "f32"):
        if tag in stem_low:
            for p in candidates:
                if tag in p.name.lower():
                    return p
            break
    return candidates[0]


def _find_vision_encoder_model(
    search_dirs: list[Path],
    *,
    model_stem: str = "",
) -> Path | None:
    """Locate `vision_encoder*.onnx` in search dirs (directly or under `onnx/`)."""
    candidates: list[Path] = []
    seen: set[Path] = set()
    for d in search_dirs:
        base = Path(d)
        for sub in (base, base / "onnx"):
            if not sub.is_dir():
                continue
            for pattern in ("vision_encoder*.onnx", "vision_model*.onnx"):
                for p in sorted(sub.glob(pattern)):
                    if not p.is_file():
                        continue
                    key = p.resolve()
                    if key in seen:
                        continue
                    seen.add(key)
                    candidates.append(p)
    if not candidates:
        return None
    stem_low = str(model_stem).lower()
    for tag in ("q4f16", "fp16", "q4", "int8", "q8", "f32"):
        if tag in stem_low:
            for p in candidates:
                if tag in p.name.lower():
                    return p
            break
    for tag in ("q4f16", "fp16", "q4", "quantized", "f32"):
        for p in candidates:
            if tag in p.name.lower():
                return p
    return candidates[0]


def _embed_tokens_feed_shape(inp_shape: Any, seq_len: int) -> tuple[int, ...]:
    """Resolve batch-1 token-id feed shape for an `embed_tokens` ONNX input."""
    dims = list(inp_shape or ())
    if not dims:
        return (1, int(seq_len))
    out: list[int] = []
    for idx, dim in enumerate(dims):
        if isinstance(dim, (int, np.integer)) and not isinstance(dim, bool) and int(dim) > 0:
            out.append(int(dim))
        elif isinstance(dim, str) and dim.strip():
            low = dim.strip().lower()
            if "seq" in low or "token" in low or "length" in low:
                out.append(int(seq_len))
            else:
                out.append(1)
        else:
            out.append(int(seq_len) if idx == len(dims) - 1 else 1)
    return tuple(out)


def _inputs_embeds_hidden_size(inp: Any, llm_cfg: LlmConfig) -> int:
    """Return decoder `inputs_embeds` hidden size from ONNX shape metadata or config."""
    shape = list(getattr(inp, "shape", None) or ())
    if shape and isinstance(shape[-1], (int, np.integer)) and int(shape[-1]) > 0:
        return int(shape[-1])
    return int(llm_cfg.hidden_size)


class _EmbedTokensRunner:
    """Run a companion `embed_tokens*.onnx` model to produce calibration embeddings."""

    def __init__(self, model_path: Path) -> None:
        self.model_path = Path(model_path)
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        self.sess = ort.InferenceSession(
            str(self.model_path), sess_options=so, providers=["CPUExecutionProvider"]
        )
        ins = self.sess.get_inputs()
        outs = self.sess.get_outputs()
        if not ins or not outs:
            raise ValueError(f"embed model '{self.model_path}' has no inputs or outputs.")
        known_in = {"input_ids", "token_ids", "tokens", "ids", "input"}
        self.input = next((x for x in ins if x.name in known_in), ins[0])
        self.output = next((x for x in outs if x.name == "inputs_embeds"), None)
        if self.output is None:
            self.output = next((x for x in outs if "embed" in x.name.lower()), outs[0])
        self.input_dtype = _ort_type_to_np_dtype(self.input.type, default=np.int64)

    def embed(self, token_ids: list[int] | np.ndarray, *, hidden_size: int, target_dtype: Any) -> np.ndarray:
        ids_flat = np.asarray(token_ids).reshape(-1)
        seq_len = int(ids_flat.size)
        in_shape = _embed_tokens_feed_shape(self.input.shape, seq_len)
        if int(np.prod(in_shape)) != seq_len:
            if len(in_shape) == 2:
                in_shape = (1, seq_len)
            else:
                raise ValueError(
                    f"embed input shape {self.input.shape} cannot feed seq_len={seq_len}."
                )
        feed = np.asarray(ids_flat, dtype=self.input_dtype).reshape(in_shape)
        arr = np.asarray(self.sess.run([self.output.name], {self.input.name: feed})[0])
        want = (1, int(seq_len), int(hidden_size))
        if arr.shape != want:
            if arr.size != int(np.prod(want)):
                raise ValueError(
                    f"embed output shape {arr.shape} incompatible with expected {want}."
                )
            arr = arr.reshape(want)
        return np.ascontiguousarray(arr.astype(target_dtype, copy=False))


def _infer_llm_config(
    graph: onnx.GraphProto,
    search_dirs: list[Path],
) -> LlmConfig:
    """Build `LlmConfig` from `config.json`, `genai_config.json`, or ONNX IO tensor shapes."""
    cfg_p = _find_meta_file(search_dirs, "config.json")
    if cfg_p is not None:
        raw = json.loads(cfg_p.read_text(encoding="utf-8"))
        text_cfg = resolve_text_config(raw)
        if "hidden_size" in text_cfg and "num_hidden_layers" in text_cfg:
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
    act_rms_out: dict[str, np.ndarray] | None = None,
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
                tok = load_hf_tokenizer(tok_path)
                for pr in CALIBRATION_PROMPTS[:max_calib_prompts]:
                    ids = [int(t) for t in tok.encode(pr).ids[:max_calib_tokens]]
                    if ids:
                        prompt_seqs.append(ids)
            except Exception:
                prompt_seqs = []
        if not prompt_seqs:
            rng = np.random.default_rng(1234)
            hi_tok = max(8, min(int(llm_cfg.vocab_size), 4096))
            fb_len = max(1, min(32, int(max_calib_tokens)))
            for _ in range(min(4, max_calib_prompts)):
                prompt_seqs.append([int(x) for x in rng.integers(1, hi_tok, size=fb_len)])

        # Accumulate streaming max(|yu|) and per-prompt p99.95(|yu|) to bound host RAM.
        ymax_map: dict[str, float] = {c.y_out: 0.0 for c in candidates}
        p9995_map: dict[str, float] = {c.y_out: 0.0 for c in candidates}
        act_sq_sum: dict[str, np.ndarray] = {}
        act_row_cnt: dict[str, int] = {}
        sess_inputs = sess_cal.get_inputs()

        inputs_embeds_inp = next((inp for inp in sess_inputs if inp.name == "inputs_embeds"), None)
        embed_runner: _EmbedTokensRunner | None = None
        embed_hidden = int(llm_cfg.hidden_size)
        embed_rng = np.random.default_rng(1234)
        if inputs_embeds_inp is not None:
            embed_hidden = _inputs_embeds_hidden_size(inputs_embeds_inp, llm_cfg)
            embed_path = _find_embed_tokens_model(search_dirs, model_stem=onnx_path.stem)
            if embed_path is not None:
                try:
                    embed_runner = _EmbedTokensRunner(embed_path)
                    print(
                        f"[rewrite] calibration inputs_embeds via embed model {embed_path} "
                        f"(hidden={embed_hidden})",
                        flush=True,
                    )
                except Exception as exc:
                    print(
                        f"[rewrite] WARNING: embed model {embed_path} unavailable ({exc}); "
                        f"using deterministic random inputs_embeds "
                        f"(hidden={embed_hidden}, dtype={np.dtype(_ort_type_to_np_dtype(inputs_embeds_inp.type))})",
                        flush=True,
                    )
                    embed_runner = None
            else:
                print(
                    f"[rewrite] WARNING: no embed_tokens*.onnx found in search dirs "
                    f"{[str(d) for d in search_dirs]}; using deterministic random inputs_embeds "
                    f"(hidden={embed_hidden}, dtype={np.dtype(_ort_type_to_np_dtype(inputs_embeds_inp.type))})",
                    flush=True,
                )

        for ids in prompt_seqs:
            seq_len = len(ids)
            feeds: dict[str, np.ndarray] = {}
            for inp in sess_inputs:
                np_dt = _ort_type_to_np_dtype(inp.type)
                nm = inp.name
                if nm == "input_ids":
                    feeds[nm] = np.asarray([ids], dtype=np_dt)
                elif nm == "inputs_embeds":
                    emb_val: np.ndarray | None = None
                    if embed_runner is not None:
                        try:
                            emb_val = embed_runner.embed(
                                ids, hidden_size=embed_hidden, target_dtype=np_dt
                            )
                        except Exception as exc:
                            print(
                                f"[rewrite] WARNING: embed model run failed ({exc}); "
                                f"using deterministic random inputs_embeds for calibration",
                                flush=True,
                            )
                            embed_runner = None
                    if emb_val is None:
                        emb_val = embed_rng.normal(
                            0.0, 0.02, size=(1, seq_len, embed_hidden)
                        ).astype(np_dt)
                    feeds[nm] = emb_val
                elif nm == "attention_mask":
                    feeds[nm] = np.ones((1, seq_len), dtype=np_dt)
                elif nm == "position_ids":
                    feeds[nm] = _calibration_position_ids_for_input(seq_len, inp)
                elif nm == "cache_position":
                    feeds[nm] = np.arange(seq_len, dtype=np_dt)
                elif nm == "num_logits_to_keep":
                    # Optimum's export slices `[-num_logits_to_keep:]` before the LM head;
                    # `1` selects only the last position (lowest calibration compute).
                    feeds[nm] = _calibration_scalar_for_input(1, inp)
                elif nm == "use_cache_branch":
                    feeds[nm] = np.asarray([False], dtype=np.bool_)
                elif _is_state_input_name(nm):
                    feeds[nm] = _initial_state_array_for_input(
                        inp,
                        fallback_n_kv=llm_cfg.num_key_value_heads,
                        fallback_head_dim=llm_cfg.head_dim,
                    )
                else:
                    raise ValueError(f"Unsupported calibration graph input '{nm}' ({inp.type}, shape={inp.shape}).")

            vals = sess_cal.run(None, feeds)
            seen_x_this_prompt: set[str] = set()
            for c in candidates:
                x_val = vals[out_idx[c.x_in]].astype(np.float32).reshape(-1, c.k_dim)
                if act_rms_out is not None and c.x_in not in seen_x_this_prompt:
                    seen_x_this_prompt.add(c.x_in)
                    sq = np.sum(x_val.astype(np.float64) * x_val.astype(np.float64), axis=0)
                    if c.x_in in act_sq_sum:
                        act_sq_sum[c.x_in] += sq
                        act_row_cnt[c.x_in] += int(x_val.shape[0])
                    else:
                        act_sq_sum[c.x_in] = sq
                        act_row_cnt[c.x_in] = int(x_val.shape[0])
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

        if act_rms_out is not None:
            for x_name, sq in act_sq_sum.items():
                cnt = max(1, act_row_cnt.get(x_name, 1))
                act_rms_out[x_name] = np.sqrt(sq / float(cnt) + 1e-12).astype(np.float32)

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
# Post-Rewrite Redundant Cast Folding (SW1.3) & LM-Head Last-Token Slice (SW2.1)
# --------------------------------------------------------------------------- #

_LOSSLESS_ROUNDTRIP_CAST_PAIRS: frozenset[tuple[int, int]] = frozenset({
    (int(TensorProto.FLOAT16), int(TensorProto.FLOAT)),
    (int(TensorProto.BFLOAT16), int(TensorProto.FLOAT)),
    (int(TensorProto.FLOAT16), int(TensorProto.DOUBLE)),
    (int(TensorProto.BFLOAT16), int(TensorProto.DOUBLE)),
    (int(TensorProto.FLOAT), int(TensorProto.DOUBLE)),
})

_TYPE_PRESERVING_ALL_OUTS_OPS: frozenset[str] = frozenset({
    "Abs",
    "Neg",
    "Exp",
    "Log",
    "Sqrt",
    "Reciprocal",
    "Sin",
    "Cos",
    "Tanh",
    "Erf",
    "Floor",
    "Ceil",
    "Round",
    "Clip",
    "Sigmoid",
    "Relu",
    "Silu",
    "Gelu",
    "FastGelu",
    "QuickGelu",
    "Softplus",
    "Softmax",
    "LogSoftmax",
    "LeakyRelu",
    "Elu",
    "HardSigmoid",
    "HardSwish",
    "Identity",
    "Add",
    "Sub",
    "Mul",
    "Div",
    "Pow",
    "Max",
    "Min",
    "Mod",
    "Sum",
    "Mean",
    "CumSum",
    "Trilu",
    "MatMul",
    "Gemm",
    "MatMulNBits",
    "ReduceMax",
    "ReduceMin",
    "ReduceSum",
    "ReduceMean",
    "ReduceProd",
    "ReduceL1",
    "ReduceL2",
    "ReduceLogSum",
    "ReduceLogSumExp",
    "ReduceSumSquare",
    "Reshape",
    "Transpose",
    "Slice",
    "Squeeze",
    "Unsqueeze",
    "Flatten",
    "Expand",
    "Tile",
    "Pad",
    "Split",
    "Concat",
    "Gather",
    "GatherElements",
    "GatherND",
    "ScatterElements",
    "ScatterND",
    "Resize",
    "DepthToSpace",
    "SpaceToDepth",
    "ReverseSequence",
})

_TYPE_PRESERVING_OUT0_OPS: frozenset[str] = frozenset({
    "SimplifiedLayerNormalization",
    "RMSNormalization",
    "LayerNormalization",
    "Dropout",
    "TopK",
    "RotaryEmbedding",
    "GroupQueryAttention",
    "MultiHeadAttention",
    "CausalConvWithState",
    "LinearAttention",
})

_INT64_OUT_OPS: frozenset[str] = frozenset({
    "Shape",
    "Size",
    "ArgMax",
    "ArgMin",
    "NonZero",
})

_BOOL_OUT_OPS: frozenset[str] = frozenset({
    "Equal",
    "Less",
    "Greater",
    "LessOrEqual",
    "GreaterOrEqual",
    "Not",
    "And",
    "Or",
    "Xor",
    "IsNaN",
    "IsInf",
})

_HOISTABLE_LM_NORM_OPS: frozenset[str] = frozenset({
    "SimplifiedLayerNormalization",
    "RMSNormalization",
    "LayerNormalization",
})

_HOISTABLE_PRE_LM_OPS: frozenset[str] = _HOISTABLE_LM_NORM_OPS | {"Cast"}

_INT64_MAX = 9223372036854775807


def _collect_nested_subgraph_inputs(graph: onnx.GraphProto) -> set[str]:
    """Return all tensor names referenced inside nested node `GRAPH`/`GRAPHS` attributes."""
    used: set[str] = set()
    for nd in graph.node:
        for attr in nd.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                used.update(_collect_subgraph_inputs(attr.g))
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for sg in attr.graphs:
                    used.update(_collect_subgraph_inputs(sg))
    return used


def _constant_node_elem_type(nd: onnx.NodeProto) -> int | None:
    for a in nd.attribute:
        if a.name == "value" and a.type == onnx.AttributeProto.TENSOR and a.t.data_type:
            return int(a.t.data_type)
        if a.name in ("value_float", "value_floats"):
            return int(TensorProto.FLOAT)
        if a.name in ("value_int", "value_ints"):
            return int(TensorProto.INT64)
        if a.name in ("value_string", "value_strings"):
            return int(TensorProto.STRING)
    return None


def _infer_graph_elem_types(
    graph: onnx.GraphProto,
    known_elem_types: Mapping[str, int] | None = None,
) -> dict[str, int]:
    """Propagate known tensor element types through inputs, initializers, Casts, and type-preserving ops."""
    dt: dict[str, int] = {}
    for vi in list(graph.input) + list(graph.output) + list(graph.value_info):
        if vi.name and vi.type.HasField("tensor_type") and vi.type.tensor_type.elem_type:
            dt[vi.name] = int(vi.type.tensor_type.elem_type)
    for t in graph.initializer:
        if t.name and t.data_type:
            dt[t.name] = int(t.data_type)
    if known_elem_types is not None:
        for k, v in known_elem_types.items():
            if k and v:
                dt.setdefault(str(k), int(v))

    for nd in graph.node:
        op = nd.op_type
        if op == "Cast":
            to_dt = _get_int_attr(nd, "to", 0)
            if to_dt and nd.output and nd.output[0]:
                dt[nd.output[0]] = to_dt
        elif op == "Constant":
            c_dt = _constant_node_elem_type(nd)
            if c_dt and nd.output and nd.output[0]:
                dt[nd.output[0]] = c_dt
        elif op == "ConstantOfShape":
            if nd.output and nd.output[0]:
                c_dt = _constant_node_elem_type(nd) or int(TensorProto.FLOAT)
                dt.setdefault(nd.output[0], c_dt)
        elif op in _INT64_OUT_OPS:
            if nd.output and nd.output[0]:
                dt.setdefault(nd.output[0], int(TensorProto.INT64))
        elif op in _BOOL_OUT_OPS:
            if nd.output and nd.output[0]:
                dt.setdefault(nd.output[0], int(TensorProto.BOOL))
        elif nd.domain == LITENPU_CUSTOM_OP_DOMAIN and op == LITENPU_CUSTOM_OP_NAME:
            has_wf = any(a.name == "wrapper_fusion_version" for a in nd.attribute)
            out_casts = _get_ints_attr(nd, "wrapper_out_casts") if has_wf else None
            uni_cast = _get_int_attr(nd, "wrapper_out_cast", 0) if has_wf else 0
            for j, o_nm in enumerate(nd.output):
                if not o_nm:
                    continue
                if has_wf:
                    if out_casts is not None and j < len(out_casts):
                        c_dt = int(out_casts[j])
                    else:
                        c_dt = uni_cast if uni_cast > 0 else 0
                    dt[o_nm] = c_dt if c_dt > 0 else int(TensorProto.FLOAT)
                else:
                    dt[o_nm] = int(TensorProto.FLOAT)
        elif op == "Where":
            if len(nd.input) >= 2 and nd.output and nd.output[0]:
                in_dt = dt.get(nd.input[1]) or (dt.get(nd.input[2]) if len(nd.input) >= 3 else None)
                if in_dt:
                    dt.setdefault(nd.output[0], in_dt)
        elif op == "SkipSimplifiedLayerNormalization":
            if nd.input and nd.input[0] in dt:
                in_dt = dt[nd.input[0]]
                if len(nd.output) >= 1 and nd.output[0]:
                    dt.setdefault(nd.output[0], in_dt)
                if len(nd.output) >= 4 and nd.output[3]:
                    dt.setdefault(nd.output[3], in_dt)
        elif op in _TYPE_PRESERVING_ALL_OUTS_OPS:
            if nd.input and nd.input[0] in dt:
                in_dt = dt[nd.input[0]]
                for o_nm in nd.output:
                    if o_nm:
                        dt.setdefault(o_nm, in_dt)
        elif op in _TYPE_PRESERVING_OUT0_OPS:
            if nd.input and nd.input[0] in dt and nd.output and nd.output[0]:
                dt.setdefault(nd.output[0], dt[nd.input[0]])
    return dt


def _rewrite_graph_nodes_and_inputs(
    graph: onnx.GraphProto,
    removed_indices: set[int],
    repl: Mapping[str, str],
) -> None:
    def _resolve(name: str) -> str:
        cur = name
        seen: set[str] = set()
        while cur in repl and cur not in seen:
            seen.add(cur)
            cur = repl[cur]
        return cur

    kept: list[onnx.NodeProto] = []
    for idx, nd in enumerate(graph.node):
        if idx in removed_indices:
            continue
        if repl:
            for i_idx, inp in enumerate(nd.input):
                if inp and inp in repl:
                    nd.input[i_idx] = _resolve(inp)
        kept.append(nd)
    graph.ClearField("node")
    graph.node.extend(kept)


def _fold_redundant_casts(
    graph: onnx.GraphProto,
    *,
    known_elem_types: Mapping[str, int] | None = None,
) -> dict[str, int]:
    """Deterministically eliminate safe redundant `Cast` nodes in `graph` (SW1.3).

    Folds ONLY mathematically exact, bit-preserving patterns:
      1. Identity `Cast(T -> T)` (when output is not a graph output / subgraph ref).
      2. Redundant fan-out duplicate `Cast(x, to=T)` (keeps earliest topological
         `Cast`, rewires non-graph-output duplicates to reuse its output).
      3. Lossless round-trip `Cast(T0 -> T1) -> Cast(T1 -> T0)` where `(T0, T1)`
         is strictly lossless (`FP16->FP32->FP16`, `BF16->FP32->BF16`, or
         widening to `DOUBLE` and back), the intermediate tensor has no other
         consumers and is not a graph output, and the final output is not a graph
         output.

    NEVER folds lossy narrowing round-trips such as `FP32 -> FP16 -> FP32`.
    """
    graph_outputs = {o.name for o in graph.output if o.name}
    subgraph_refs = _collect_nested_subgraph_inputs(graph)
    pinned_outputs = graph_outputs | subgraph_refs

    counts = {"identity": 0, "roundtrip": 0, "dedup": 0}

    while True:
        elem_types = _infer_graph_elem_types(graph, known_elem_types=known_elem_types)

        # Pass A: Identity Cast(T -> T).
        id_removed: set[int] = set()
        id_repl: dict[str, str] = {}
        for idx, nd in enumerate(graph.node):
            if nd.op_type != "Cast" or len(nd.input) != 1 or len(nd.output) != 1:
                continue
            x_in, y_out = nd.input[0], nd.output[0]
            if not x_in or not y_out or y_out in pinned_outputs:
                continue
            to_dt = _get_int_attr(nd, "to", 0)
            if to_dt and elem_types.get(x_in) == to_dt:
                id_removed.add(idx)
                id_repl[y_out] = x_in
        if id_removed:
            _rewrite_graph_nodes_and_inputs(graph, id_removed, id_repl)
            counts["identity"] += len(id_removed)
            continue

        # Pass B: Duplicate fan-out Cast(x, to=T) deduplication.
        first_cast: dict[tuple[str, int, int], str] = {}
        dedup_removed: set[int] = set()
        dedup_repl: dict[str, str] = {}
        for idx, nd in enumerate(graph.node):
            if nd.op_type != "Cast" or len(nd.input) != 1 or len(nd.output) != 1:
                continue
            x_in, y_out = nd.input[0], nd.output[0]
            to_dt = _get_int_attr(nd, "to", 0)
            if not x_in or not y_out or not to_dt:
                continue
            sat = _get_int_attr(nd, "saturate", 1)
            key = (x_in, to_dt, sat)
            if key not in first_cast:
                first_cast[key] = y_out
            elif y_out not in pinned_outputs:
                dedup_removed.add(idx)
                dedup_repl[y_out] = first_cast[key]
        if dedup_removed:
            _rewrite_graph_nodes_and_inputs(graph, dedup_removed, dedup_repl)
            counts["dedup"] += len(dedup_removed)
            continue

        # Pass C: Lossless round-trip Cast(T0 -> T1) -> Cast(T1 -> T0).
        prod_map: dict[str, tuple[int, onnx.NodeProto]] = {}
        cons_count: dict[str, int] = {}
        for idx, nd in enumerate(graph.node):
            for o in nd.output:
                if o:
                    prod_map[o] = (idx, nd)
            for inp in nd.input:
                if inp:
                    cons_count[inp] = cons_count.get(inp, 0) + 1
        for pin in pinned_outputs:
            cons_count[pin] = cons_count.get(pin, 0) + 1

        rt_removed: set[int] = set()
        rt_repl: dict[str, str] = {}
        for idx, nd in enumerate(graph.node):
            if idx in rt_removed or nd.op_type != "Cast" or len(nd.input) != 1 or len(nd.output) != 1:
                continue
            mid, y_out = nd.input[0], nd.output[0]
            to2 = _get_int_attr(nd, "to", 0)
            if not mid or not y_out or not to2 or y_out in pinned_outputs:
                continue
            if mid in pinned_outputs or cons_count.get(mid, 0) != 1:
                continue
            prod = prod_map.get(mid)
            if prod is None:
                continue
            p_idx, p_nd = prod
            if p_idx in rt_removed or p_nd.op_type != "Cast" or len(p_nd.input) != 1 or len(p_nd.output) != 1:
                continue
            x_src = p_nd.input[0]
            if not x_src or x_src in rt_repl:
                continue
            to1 = _get_int_attr(p_nd, "to", 0)
            t0 = elem_types.get(x_src)
            if t0 is not None and to2 == t0 and (t0, to1) in _LOSSLESS_ROUNDTRIP_CAST_PAIRS:
                rt_removed.add(p_idx)
                rt_removed.add(idx)
                rt_repl[y_out] = x_src
        if rt_removed:
            _rewrite_graph_nodes_and_inputs(graph, rt_removed, rt_repl)
            counts["roundtrip"] += len(rt_removed)
            continue

        break

    total = counts["identity"] + counts["roundtrip"] + counts["dedup"]
    if total > 0 and graph.value_info:
        live_names = (
            {i.name for i in graph.input if i.name}
            | {t.name for t in graph.initializer if t.name}
            | graph_outputs
            | {o for nd in graph.node for o in nd.output if o}
        )
        kept_vi = [vi for vi in graph.value_info if vi.name in live_names]
        graph.ClearField("value_info")
        graph.value_info.extend(kept_vi)

    return {
        "total": int(total),
        "identity": int(counts["identity"]),
        "roundtrip": int(counts["roundtrip"]),
        "dedup": int(counts["dedup"]),
    }


def _read_const_int64_values(
    name: str,
    init_map: Mapping[str, onnx.TensorProto],
    prod_map: Mapping[str, tuple[int, onnx.NodeProto]],
    base_dir: Path | None = None,
) -> list[int] | None:
    if name in init_map:
        tp = init_map[name]
        if tp.data_location == TensorProto.EXTERNAL:
            if base_dir is None:
                return None
            arr = _load_init_array(tp, base_dir)
        else:
            arr = np.asarray(numpy_helper.to_array(tp))
        if np.issubdtype(arr.dtype, np.integer):
            return [int(v) for v in arr.reshape(-1)]
        return None
    prod = prod_map.get(name)
    if prod is not None and prod[1].op_type == "Constant":
        for a in prod[1].attribute:
            if a.name == "value" and a.type == onnx.AttributeProto.TENSOR:
                arr = np.asarray(numpy_helper.to_array(a.t))
                if np.issubdtype(arr.dtype, np.integer):
                    return [int(v) for v in arr.reshape(-1)]
            if a.name == "value_int" and a.type == onnx.AttributeProto.INT:
                return [int(a.i)]
            if a.name == "value_ints" and a.type == onnx.AttributeProto.INTS:
                return [int(v) for v in a.ints]
    return None


def _is_const_1d_or_scalar(
    name: str,
    init_map: Mapping[str, onnx.TensorProto],
    prod_map: Mapping[str, tuple[int, onnx.NodeProto]],
) -> bool:
    cur = name
    for _ in range(3):
        if cur in init_map:
            dims = list(init_map[cur].dims)
            return len(dims) <= 1 or all(int(d) == 1 for d in dims[:-1])
        prod = prod_map.get(cur)
        if prod is None:
            return False
        p_nd = prod[1]
        if p_nd.op_type == "Constant":
            for a in p_nd.attribute:
                if a.name == "value" and a.type == onnx.AttributeProto.TENSOR:
                    dims = list(a.t.dims)
                    return len(dims) <= 1 or all(int(d) == 1 for d in dims[:-1])
                if a.name in ("value_float", "value_int", "value_floats", "value_ints"):
                    return True
            return False
        if p_nd.op_type in ("Cast", "Reshape", "Squeeze") and p_nd.input:
            cur = p_nd.input[0]
            continue
        return False
    return False


def _is_seq_axis_slice_or_gather(
    nd: onnx.NodeProto,
    init_map: Mapping[str, onnx.TensorProto],
    prod_map: Mapping[str, tuple[int, onnx.NodeProto]],
    base_dir: Path | None = None,
) -> bool:
    if nd.op_type == "Slice":
        if len(nd.input) >= 4 and nd.input[3]:
            axes_vals = _read_const_int64_values(nd.input[3], init_map, prod_map, base_dir)
            if axes_vals is None:
                return True
            return any(a in (1, -2) for a in axes_vals)
        if len(nd.input) >= 2:
            # Opset >= 10 Slice with omitted `axes` defaults to [0, 1, ...].
            starts_vals = _read_const_int64_values(nd.input[1], init_map, prod_map, base_dir)
            return starts_vals is None or len(starts_vals) >= 2
        # Opset < 10 attribute-based Slice.
        axes_attr = _get_ints_attr(nd, "axes")
        if axes_attr is not None:
            return any(a in (1, -2) for a in axes_attr)
        starts_attr = _get_ints_attr(nd, "starts")
        return starts_attr is not None and len(starts_attr) >= 2
    if nd.op_type == "Gather":
        # axis=0 is token embedding Gather; sequence-axis slice uses axis=1 or -2.
        return _get_int_attr(nd, "axis", 0) in (1, -2)
    return False


def _unique_tensor_name(base: str, existing: set[str]) -> str:
    if base not in existing:
        existing.add(base)
        return base
    k = 1
    while f"{base}_{k}" in existing:
        k += 1
    cand = f"{base}_{k}"
    existing.add(cand)
    return cand


def _slice_lm_head_last_token(
    model_proto: onnx.ModelProto,
    *,
    base_dir: Path | None = None,
) -> tuple[bool, str]:
    """Insert a last-token `Slice` (`[B, S, H] -> [B, 1, H]`) before retained host `lm_head` (SW2.1).

    Hoists the slice before sole-consumer final normalization/Cast ops
    (`SimplifiedLayerNormalization`, `RMSNormalization`, `LayerNormalization`,
    `Cast`) when safe so even the final norm executes on 1 token during prefill.
    Skips cleanly (returning `(False, note)`) when the graph already has
    `num_logits_to_keep`, already slices the sequence axis before `lm_head`,
    uses `logits` internally, or lacks a retained rank-3 host `lm_head`.
    """
    graph = model_proto.graph
    if any(gi.name == "num_logits_to_keep" for gi in graph.input):
        return False, "skipped: graph already has num_logits_to_keep input"

    init_map = {t.name: t for t in graph.initializer}
    prod_map: dict[str, tuple[int, onnx.NodeProto]] = {}
    cons_map: dict[str, list[tuple[int, onnx.NodeProto]]] = {}
    for idx, nd in enumerate(graph.node):
        for o in nd.output:
            if o:
                prod_map[o] = (idx, nd)
        for inp in nd.input:
            if inp:
                cons_map.setdefault(inp, []).append((idx, nd))

    graph_out_names = {o.name for o in graph.output if o.name}
    subgraph_refs = _collect_nested_subgraph_inputs(graph)

    # Locate the `logits` graph output ValueInfoProto.
    logits_vi: onnx.ValueInfoProto | None = next(
        (o for o in graph.output if o.name == "logits"), None
    )
    if logits_vi is None:
        cands_3d = [
            o
            for o in graph.output
            if o.type.HasField("tensor_type")
            and len(o.type.tensor_type.shape.dim) == 3
            and o.type.tensor_type.shape.dim[-1].dim_value >= 1024
        ]
        if len(cands_3d) == 1:
            logits_vi = cands_3d[0]
    if logits_vi is None or not logits_vi.name:
        return False, "skipped: no logits graph output found"

    logits_name = logits_vi.name
    if logits_vi.type.HasField("tensor_type"):
        logits_dims = logits_vi.type.tensor_type.shape.dim
        if len(logits_dims) != 3:
            return False, f"skipped: logits output is not rank-3 (rank={len(logits_dims)})"

    # Ensure `logits` is strictly a graph output (never consumed internally).
    if cons_map.get(logits_name) or logits_name in subgraph_refs:
        return False, "skipped: logits output is consumed by internal node(s)"

    # Trace backwards from `logits` through 0..3 sole-consumer Cast / const-bias Add ops to host lm_head.
    cur = logits_name
    post_chain_tensors: list[str] = [logits_name]
    lm_idx: int | None = None
    lm_nd: onnx.NodeProto | None = None
    for _ in range(4):
        prod = prod_map.get(cur)
        if prod is None:
            break
        p_idx, p_nd = prod
        if p_nd.op_type == "MatMulNBits" and len(p_nd.input) >= 3 and p_nd.input[0] and p_nd.input[0] not in init_map and p_nd.input[1] in init_map:
            lm_idx, lm_nd = p_idx, p_nd
            break
        if (
            p_nd.op_type == "MatMul"
            and len(p_nd.input) >= 2
            and p_nd.input[0]
            and p_nd.input[0] not in init_map
            and _trace_const_weight(p_nd.input[1], init_map, prod_map) is not None
        ):
            lm_idx, lm_nd = p_idx, p_nd
            break
        if p_nd.op_type == "Cast" and len(p_nd.input) == 1 and p_nd.input[0]:
            nxt = p_nd.input[0]
            c_list = cons_map.get(nxt, ())
            if nxt in graph_out_names or nxt in subgraph_refs or len(c_list) != 1 or c_list[0][0] != p_idx:
                break
            post_chain_tensors.append(nxt)
            cur = nxt
            continue
        if p_nd.op_type == "Add" and len(p_nd.input) == 2:
            a0, a1 = p_nd.input[0], p_nd.input[1]
            c0 = _is_const_1d_or_scalar(a0, init_map, prod_map)
            c1 = _is_const_1d_or_scalar(a1, init_map, prod_map)
            if c0 != c1:
                act_in = a1 if c0 else a0
                c_list = cons_map.get(act_in, ())
                if (
                    act_in
                    and act_in not in graph_out_names
                    and act_in not in subgraph_refs
                    and len(c_list) == 1
                    and c_list[0][0] == p_idx
                ):
                    post_chain_tensors.append(act_in)
                    cur = act_in
                    continue
        break

    if lm_nd is None or lm_idx is None:
        return False, "skipped: no eligible retained host MatMul/MatMulNBits lm_head node found"

    # Check if an existing sequence-axis Slice/Gather already precedes lm_head (directly or
    # through final norm/Cast/Identity ops).
    probe = lm_nd.input[0]
    for _ in range(5):
        p_probe = prod_map.get(probe)
        if p_probe is None:
            break
        pr_idx, pr_nd = p_probe
        if _is_seq_axis_slice_or_gather(pr_nd, init_map, prod_map, base_dir=base_dir):
            return (
                False,
                f"skipped: existing sequence-axis {pr_nd.op_type} ('{pr_nd.name or pr_idx}') already precedes lm_head",
            )
        if pr_nd.op_type in (_HOISTABLE_PRE_LM_OPS | {"Identity"}) and pr_nd.input and pr_nd.input[0]:
            probe = pr_nd.input[0]
            continue
        break

    # Hoist Slice insertion point before sole-consumer final norm / Cast ops when safe.
    anchor_idx = lm_idx
    anchor_nd = lm_nd
    cur_x = lm_nd.input[0]
    hoisted_ops: list[str] = []
    sliced_tensors: list[str] = list(post_chain_tensors)

    while cur_x:
        prod = prod_map.get(cur_x)
        if prod is None:
            break
        p_idx, p_nd = prod
        if p_nd.op_type not in _HOISTABLE_PRE_LM_OPS:
            break
        if cur_x in graph_out_names or cur_x in subgraph_refs:
            break
        c_list = cons_map.get(cur_x, ())
        if len(c_list) != 1 or c_list[0][0] != anchor_idx:
            break
        if sum(1 for inp in anchor_nd.input if inp == cur_x) != 1:
            break
        other_out_used = False
        for o_nm in p_nd.output:
            if not o_nm or o_nm == cur_x:
                continue
            if o_nm in graph_out_names or o_nm in subgraph_refs or cons_map.get(o_nm):
                other_out_used = True
                break
        if other_out_used:
            break
        if p_nd.op_type in _HOISTABLE_LM_NORM_OPS:
            if _get_int_attr(p_nd, "axis", -1) not in (-1, 2):
                break
        if not p_nd.input or not p_nd.input[0] or p_nd.input[0] in init_map:
            break
        sliced_tensors.append(cur_x)
        hoisted_ops.append(p_nd.op_type)
        anchor_idx = p_idx
        anchor_nd = p_nd
        cur_x = p_nd.input[0]

    # Build and insert opset-compatible Slice([B, S, H] -> [B, 1, H]) right before anchor_idx.
    existing_names = (
        {i.name for i in graph.input if i.name}
        | {o.name for o in graph.output if o.name}
        | {t.name for t in graph.initializer if t.name}
        | {o for nd in graph.node for o in nd.output if o}
    )
    slice_out_name = _unique_tensor_name("__lnpu_lm_slice_out", existing_names)
    ai_opset = next(
        (int(o.version) for o in model_proto.opset_import if o.domain in ("", "ai.onnx")), 14
    )
    if ai_opset >= 10:
        starts_name = _unique_tensor_name("__lnpu_lm_slice_starts", existing_names)
        ends_name = _unique_tensor_name("__lnpu_lm_slice_ends", existing_names)
        axes_name = _unique_tensor_name("__lnpu_lm_slice_axes", existing_names)
        graph.initializer.extend([
            numpy_helper.from_array(np.array([-1], dtype=np.int64), starts_name),
            numpy_helper.from_array(np.array([_INT64_MAX], dtype=np.int64), ends_name),
            numpy_helper.from_array(np.array([1], dtype=np.int64), axes_name),
        ])
        slice_node = helper.make_node(
            "Slice",
            [cur_x, starts_name, ends_name, axes_name],
            [slice_out_name],
            name="__lnpu_lm_head_last_token_slice",
        )
    else:
        slice_node = helper.make_node(
            "Slice",
            [cur_x],
            [slice_out_name],
            name="__lnpu_lm_head_last_token_slice",
            starts=[-1],
            ends=[_INT64_MAX],
            axes=[1],
        )

    anchor_nd.input[0] = slice_out_name
    nodes_list = list(graph.node)
    nodes_list.insert(anchor_idx, slice_node)
    graph.ClearField("node")
    graph.node.extend(nodes_list)

    # Update `logits` graph output (and any matching value_info along the sliced chain)
    # so axis 1 cleanly reflects the sliced single-token output dimension (`1`).
    if logits_vi.type.HasField("tensor_type") and len(logits_vi.type.tensor_type.shape.dim) == 3:
        d1 = logits_vi.type.tensor_type.shape.dim[1]
        d1.ClearField("dim_param")
        d1.dim_value = 1
    sliced_set = set(sliced_tensors)
    for vi in graph.value_info:
        if (
            vi.name in sliced_set
            and vi.type.HasField("tensor_type")
            and len(vi.type.tensor_type.shape.dim) == 3
        ):
            d1 = vi.type.tensor_type.shape.dim[1]
            d1.ClearField("dim_param")
            d1.dim_value = 1

    if hoisted_ops:
        chain_desc = " -> ".join(reversed(hoisted_ops))
        return True, f"sliced before {chain_desc} -> lm_head ({lm_nd.op_type})"
    return True, f"sliced directly before lm_head ({lm_nd.op_type})"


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

def _copy_onnx_sidecar_with_external_data(model_path: Path, out_dir: Path) -> str:
    """Copy an ONNX sidecar plus referenced external data files into `out_dir`.

    Preserves relative external-data locations so ORT can load the copied sidecar
    from the deployment bundle directory. Returns the bundle-relative ONNX filename.
    """
    model_path = Path(model_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dst_onnx = out_dir / model_path.name
    if model_path.resolve() != dst_onnx.resolve():
        shutil.copy2(model_path, dst_onnx)

    sidecar_meta = onnx.load(str(model_path), load_external_data=False)
    copied: set[tuple[Path, Path]] = set()
    for init in sidecar_meta.graph.initializer:
        if init.data_location != TensorProto.EXTERNAL:
            continue
        for kv in init.external_data:
            if kv.key != "location" or not kv.value:
                continue
            rel_loc = Path(kv.value)
            if rel_loc.is_absolute() or ".." in rel_loc.parts:
                rel_loc = Path(rel_loc.name)
            src_data = model_path.parent / rel_loc
            dst_data = out_dir / rel_loc
            key = (src_data, dst_data)
            if key in copied:
                continue
            copied.add(key)
            if not src_data.is_file():
                raise FileNotFoundError(
                    f"sidecar model external data file missing: {src_data} "
                    f"(referenced by {model_path})"
                )
            dst_data.parent.mkdir(parents=True, exist_ok=True)
            if src_data.resolve() != dst_data.resolve():
                shutil.copy2(src_data, dst_data)
    return model_path.name


def _copy_embed_tokens_sidecar(embed_path: Path, out_dir: Path) -> str:
    """Copy `embed_tokens*.onnx` plus referenced external data files into `out_dir`."""
    return _copy_onnx_sidecar_with_external_data(embed_path, out_dir)


def emit_llm_ep_context_model(
    model_proto: onnx.ModelProto,
    *,
    hw_cfg: HardwareConfig,
    embed_mode: int = 1,
    out_dir: Path | str | None = None,
    pkgs_dir: Path | str | None = None,
    sidecar_subdir: str = "epctx",
    onnx_model_filename: str = "",
    ep_sdk_version: str | None = None,
    notes: str = "",
    hw_config_id: int = 0,
    max_size: int | None = None,
) -> onnx.ModelProto:
    """Convert LLM `LiteNPUSubgraph` nodes into canonical `com.microsoft::EPContext` nodes via `ep_context.py`."""
    return _ep_context.convert_litenpu_model_to_ep_context(
        model_proto,
        hw_config=hw_cfg,
        embed_mode=embed_mode,
        sidecar_dir=out_dir,
        pkgs_dir=pkgs_dir,
        sidecar_subdir=sidecar_subdir,
        onnx_model_filename=onnx_model_filename,
        ep_sdk_version=ep_sdk_version,
        notes=notes,
        hw_config_id=hw_config_id,
        max_size=max_size,
    )


def emit_llm_ep_context_node(**kwargs: Any) -> onnx.NodeProto:
    """Emit one canonical `com.microsoft::EPContext` node via the single `ep_context.py` serializer."""
    return _ep_context.build_ep_context_node_from_subgraph(**kwargs)


def rewrite_onnx_llm_bundle(
    onnx_path: Path,
    hw_cfg: HardwareConfig,
    out_dir: Path,
    *,
    prefill_m: int = 32,
    prefill_m_tiers: str | Sequence[int] | None = None,
    allow_more_tiers: bool = False,
    enable_wrapper_fusion: bool = True,
    onchip_io_staging: str = "force_m1",
    internal_tile_blocked: str = "auto",
    block_size: int = 32,
    w4_calib: str = "auto",
    w4_scheme: str = "asym",
    reblock_nbits: bool = False,
    lm_head_dtype: str = "keep",
    slice_lm_head_last_token: bool = True,
    max_offload_out_features: int = 65536,
    max_calib_prompts: int = 6,
    max_calib_tokens: int = 64,
    tokenizer_dir: Path | None = None,
    workers: int = 4,
    repo_id: str | None = None,
    parallel_profile: str | None = None,
    num_cores: int | None = None,
    hw_dir: Path | str | None = None,
    policy_path: Path | str | None = None,
    output_format: str = "custom_op",
    ep_embed_mode: int = 0,
) -> dict[str, Any]:
    """Rewrite an existing ONNX LLM into a LiteNPU W4A8 + ORT bundle."""
    t0 = time.monotonic()
    out_fmt = _ep_context.normalize_output_format(output_format)
    embed_mode_norm = _ep_context.validate_embed_mode(ep_embed_mode)
    norm_onchip = parse_onchip_io_staging_mode(onchip_io_staging)
    norm_tb = parse_internal_tile_blocked_mode(internal_tile_blocked)
    eff_target_bs = validate_w4_block_size(block_size, hw_cfg)
    eff_scheme = str(w4_scheme).strip().lower()
    if eff_scheme not in SUPPORTED_W4_SCHEMES:
        raise ValueError(
            f"Unsupported w4_scheme={w4_scheme!r}; expected one of {SUPPORTED_W4_SCHEMES}."
        )
    eff_calib_mode = resolve_w4_calib_mode(w4_calib, eff_target_bs, has_act_rms=True)
    record_calib_meta = (
        eff_target_bs != 32
        or eff_scheme != "asym"
        or str(w4_calib).strip().lower() != "auto"
        or bool(reblock_nbits)
    )
    resolved_tiers = parse_prefill_m_tiers(prefill_m_tiers, allow_more_tiers=allow_more_tiers)
    eff_prefill_m = int(resolved_tiers[-1]) if resolved_tiers is not None else int(prefill_m)
    onnx_path = Path(onnx_path)
    out_dir = Path(out_dir)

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

    if lm_head_dtype not in ("keep", "w4"):
        raise ValueError(f"Unsupported lm_head_dtype={lm_head_dtype!r}; expected 'keep' or 'w4'.")

    candidates, lm_head_cands = _scan_linear_candidates(
        model_proto.graph,
        init_map,
        onnx_path.parent,
        max_offload_out_features=max_offload_out_features,
        default_block_size=eff_target_bs,
    )
    lm_head_cand: _LinearCandidate | None = None
    if lm_head_dtype == "w4":
        if len(lm_head_cands) > 1:
            names = ", ".join(c.node_name for c in lm_head_cands)
            raise RuntimeError(f"Multiple LM head linear candidates found ({names}); expected exactly one.")
        lm_head_cand = lm_head_cands[0] if lm_head_cands else None
        if lm_head_cand is None:
            raise RuntimeError(
                f"lm_head_dtype='w4' requested but no eligible LM head linear node was found in {onnx_path}."
            )
        if lm_head_cand.bias_name is not None and lm_head_cand.bias_f32 is None:
            raise RuntimeError(
                f"LM head '{lm_head_cand.node_name}' has non-constant bias '{lm_head_cand.bias_name}'; "
                f"cannot offload to NPU with per-token unit normalization."
            )
    if not candidates and lm_head_cand is None:
        raise RuntimeError(
            f"No eligible decoder MatMulNBits/MatMul/Gemm linear projections found in {onnx_path}."
        )

    # Validate K divisibility against target (or preserved native) block_size before ORT calibration.
    calib_candidates = list(candidates)
    if lm_head_cand is not None:
        calib_candidates.append(lm_head_cand)
    hw_tk = int(hw_cfg.tile_k)
    for c in calib_candidates:
        if _cand_needs_reblock(
            c, eff_target_bs, hw_tile_k=hw_tk, reblock_nbits=reblock_nbits
        ):
            validate_w4_block_size(eff_target_bs, hw_cfg, k_dim=c.k_dim, label=c.node_name)
        else:
            validate_w4_block_size(c.block_size, hw_cfg, k_dim=c.k_dim, label=c.node_name)

    pkgs_dir = out_dir / "pkgs"
    pkgs_dir.mkdir(parents=True, exist_ok=True)

    # Group sibling decoder linear projections sharing the exact same (x_in, K) into one island.
    groups: list[list[_LinearCandidate]] = []
    group_key_to_idx: dict[tuple[str, int], int] = {}
    for c in candidates:
        key = (c.x_in, c.k_dim)
        if key not in group_key_to_idx:
            group_key_to_idx[key] = len(groups)
            groups.append([c])
        else:
            groups[group_key_to_idx[key]].append(c)

    # The LM head is always its own dedicated island (never merged with decoder siblings).
    lm_head_group_idx: int | None = None
    if lm_head_cand is not None:
        lm_head_group_idx = len(groups)
        groups.append([lm_head_cand])

    tiers_desc = f" prefill_m_tiers={list(resolved_tiers)}" if resolved_tiers is not None else ""
    wf_desc = " wrapper_fusion=on" if enable_wrapper_fusion else " wrapper_fusion=off"
    bs_desc = (
        f" block_size={eff_target_bs} w4={eff_scheme}/{eff_calib_mode}"
        if record_calib_meta
        else f" block_size={eff_target_bs}"
    )
    print(
        f"[rewrite] src={onnx_path.name} projections={len(candidates)} fused_islands={len(groups)} "
        f"lm_head={'npu:w4' if lm_head_cand is not None else 'host:keep'} "
        f"layers={llm_cfg.num_hidden_layers} prefill_m={eff_prefill_m}{tiers_desc}{wf_desc} "
        f"onchip_io_staging={norm_onchip} internal_tile_blocked={norm_tb}{bs_desc} "
        f"parallel={par_prof.name} (cores={eff_cores}, max_shards={shard_target})",
        flush=True,
    )

    # 1. Calibrate per-token unit output scales, activation RMS (when needed), & tensor element types.
    t_cal0 = time.monotonic()
    need_act_rms = (eff_calib_mode == "awq_mse") and any(
        _cand_needs_reblock(c, eff_target_bs, hw_tile_k=hw_tk, reblock_nbits=reblock_nbits)
        for c in calib_candidates
    )
    act_rms_map: dict[str, np.ndarray] | None = {} if need_act_rms else None
    out_scales, elem_types = _calibrate_via_ort_taps(
        model_proto,
        onnx_path,
        out_dir,
        calib_candidates,
        init_map,
        llm_cfg,
        search_dirs,
        max_calib_prompts=max_calib_prompts,
        max_calib_tokens=max_calib_tokens,
        act_rms_out=act_rms_map,
    )
    print(f"[rewrite] ORT tap calibration done in {time.monotonic() - t_cal0:.1f}s", flush=True)

    # 2. Build & compile {M=1, M=prefill_m} v6 `.pkg.bin` islands (or shards) in parallel.
    island_records: list[dict[str, Any]] = []
    island_attrs_list: list[dict[str, Any]] = []
    quant_acc_records: list[dict[str, float]] = []
    total_vram_1x = 0
    total_hw_steps = 0
    sharded_island_count = 0
    onchip_staged_pkg_count = 0
    onchip_staged_m1_pkg_count = 0
    onchip_staged_mgt1_pkg_count = 0
    max_onchip_arena_used_bytes = 0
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
                iname = "lm_head" if (lm_head_group_idx is not None and g_idx == lm_head_group_idx) else f"island_{g_idx:03d}"
                in_d = grp[0].k_dim
                projs_packed: list[tuple[str, np.ndarray, np.ndarray, np.ndarray | None, int, int, int, float]] = []
                outs_meta: list[dict[str, Any]] = []
                for j, cand in enumerate(grp):
                    b_pack, scales, zp_opt, eff_bs = _extract_prepacked_w4(
                        cand,
                        init_map,
                        onnx_path.parent,
                        default_block_size=eff_target_bs,
                        reblock_nbits=reblock_nbits,
                        w4_scheme=eff_scheme,
                        w4_calib=w4_calib,
                        act_rms=(act_rms_map.get(cand.x_in) if act_rms_map is not None else None),
                        hw_tile_k=hw_tk,
                        acc_out=(quant_acc_records if record_calib_meta else None),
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
                prefill_m=eff_prefill_m,
                pool=pool,
                prefill_m_tiers=resolved_tiers,
                allow_more_tiers=allow_more_tiers,
                onchip_io_staging=norm_onchip,
                internal_tile_blocked=norm_tb,
            )
            for (g_idx, iname, outs_meta, in_d), rec_i in zip(batch_extra, compiled_batch):
                total_vram_1x += int(rec_i["vram_1x_bytes"])
                total_hw_steps += int(rec_i["steps"])
                onchip_staged_pkg_count += int(rec_i.get("onchip_staged_pkg_count", 0))
                onchip_staged_m1_pkg_count += int(rec_i.get("onchip_staged_m1_pkg_count", 0))
                onchip_staged_mgt1_pkg_count += int(rec_i.get("onchip_staged_mgt1_pkg_count", 0))
                max_onchip_arena_used_bytes = max(
                    max_onchip_arena_used_bytes, int(rec_i.get("max_onchip_arena_used_bytes", 0))
                )
                island_attrs_list.append(rec_i["attrs"])
                if rec_i["num_shards"] == 1:
                    isl_rec: dict[str, Any] = {
                        "index": g_idx,
                        "name": iname,
                        "num_shards": 1,
                        "m1_pkg": rec_i["m1_file"],
                        "prefill_pkg": rec_i["prefill_file"],
                        "in_dim": in_d,
                        "outputs": outs_meta,
                        "m1_stats": rec_i["m1_stats"],
                    }
                    if resolved_tiers is not None:
                        isl_rec["tier_pkg_paths"] = list(rec_i["tier_files"])
                    island_records.append(isl_rec)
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
    for preferred_in in ("input_ids", "inputs_embeds"):
        gi = next((x for x in model_proto.graph.input if x.name == preferred_in), None)
        if gi is not None and gi.type.HasField("tensor_type"):
            dims = gi.type.tensor_type.shape.dim
            if len(dims) >= 2:
                b_sym = dims[0].dim_param or (dims[0].dim_value if dims[0].dim_value > 0 else "batch_size")
                s_sym = dims[1].dim_param or (dims[1].dim_value if dims[1].dim_value > 0 else "sequence_length")
                break

    orig_value_shapes: dict[str, list[str | int]] = {}
    for vi in list(model_proto.graph.output) + list(model_proto.graph.value_info):
        if not vi.name or not vi.type.HasField("tensor_type"):
            continue
        dims_vi = vi.type.tensor_type.shape.dim
        if not dims_vi:
            continue
        shape_list: list[str | int] = []
        for d in dims_vi:
            if d.dim_param:
                shape_list.append(d.dim_param)
            elif d.dim_value > 0:
                shape_list.append(int(d.dim_value))
            else:
                shape_list.append(0)
        orig_value_shapes[vi.name] = shape_list

    first_idx_to_group: dict[int, int] = {grp[0].node_idx: g_i for g_i, grp in enumerate(groups)}
    replaced_indices: set[int] = {c.node_idx for grp in groups for c in grp}

    new_nodes: list[onnx.NodeProto] = []
    new_value_infos: list[onnx.ValueInfoProto] = []

    for idx, nd in enumerate(model_proto.graph.node):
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

            is_lm_head_group = lm_head_group_idx is not None and g_i == lm_head_group_idx
            for j, cand in enumerate(grp):
                out_dims: list[str | int] = [b_sym, s_sym, int(cand.n_dim)]
                if is_lm_head_group:
                    orig_dims = orig_value_shapes.get(cand.y_out)
                    if (
                        orig_dims is not None
                        and len(orig_dims) == 3
                        and int(orig_dims[-1]) == int(cand.n_dim)
                    ):
                        d0 = orig_dims[0] if orig_dims[0] not in (0, None) else b_sym
                        d1 = orig_dims[1] if orig_dims[1] not in (0, None) else s_sym
                        out_dims = [d0, d1, int(cand.n_dim)]
                new_value_infos.append(
                    helper.make_tensor_value_info(npu_outs[j], TensorProto.FLOAT, out_dims)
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
    # Drop stale imported `value_info` shapes before emitting the rewritten
    # graph. Some exports annotate dynamic past/present-dependent views (e.g.
    # KV-cache repeat/shape graphs) with a fixed `sequence_length` symbol; ORT
    # then trusts that annotation on decode (`S=1`, `total_len>1`) and fails
    # with a buffer-shape mismatch. ORT re-infers standard/`com.microsoft` op
    # shapes correctly; keep only the freshly emitted LiteNPU output metadata.
    model_proto.graph.ClearField("value_info")
    model_proto.graph.value_info.extend(new_value_infos)

    wrapper_fusion_stats: dict[str, int] | None = None
    if enable_wrapper_fusion:
        wrapper_fusion_stats = fuse_litenpu_island_wrappers(
            model_proto,
            base_dir=onnx_path.parent,
            tensor_elem_types=elem_types,
        )

    # 3b. Post-rewrite safe redundant Cast elimination pass (SW1.3).
    cast_fold_stats = _fold_redundant_casts(
        model_proto.graph,
        known_elem_types=elem_types,
    )

    # 3c. Optional prefill last-token slice before retained host lm_head (SW2.1).
    lm_head_last_token_sliced = False
    lm_head_slice_note: str | None = None
    if slice_lm_head_last_token:
        if lm_head_dtype != "keep":
            lm_head_slice_note = f"skipped: lm_head_dtype={lm_head_dtype!r} (only applies to 'keep')"
        else:
            lm_head_last_token_sliced, lm_head_slice_note = _slice_lm_head_last_token(
                model_proto,
                base_dir=onnx_path.parent,
            )

    # 4. Garbage-collect offloaded weight initializers & dead constant Cast/Transpose helpers.
    rm_nodes, rm_inits = _prune_dead_const_nodes_and_inits(model_proto.graph)

    if out_fmt == "epcontext":
        model_proto = emit_llm_ep_context_model(
            model_proto,
            hw_cfg=hw_cfg,
            embed_mode=embed_mode_norm,
            out_dir=out_dir,
            pkgs_dir=pkgs_dir,
        )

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

    # Copy external embed_tokens sidecar when the decoder graph consumes `inputs_embeds`.
    embed_tokens_model: str | None = None
    if any(gi.name == "inputs_embeds" for gi in model_proto.graph.input):
        embed_path = _find_embed_tokens_model(search_dirs, model_stem=onnx_path.stem)
        if embed_path is not None:
            embed_tokens_model = _copy_embed_tokens_sidecar(embed_path, out_dir)
            print(
                f"[rewrite] copied embed sidecar {embed_path} -> {out_dir / embed_tokens_model}",
                flush=True,
            )

    # Copy optional vision sidecar (Qwen3.5 multimodal): vision_encoder*.onnx (+
    # external data) and processor/preprocessor/template metadata when present.
    vision_encoder_model: str | None = None
    processor_config_file: str | None = None
    preprocessor_config_file: str | None = None
    chat_template_file: str | None = None
    vision_path = _find_vision_encoder_model(search_dirs, model_stem=onnx_path.stem)
    if vision_path is not None:
        vision_encoder_model = _copy_onnx_sidecar_with_external_data(vision_path, out_dir)
        print(
            f"[rewrite] copied vision sidecar {vision_path} -> {out_dir / vision_encoder_model}",
            flush=True,
        )
        for manifest_key, fname, dst_attr in (
            ("processor_config", "processor_config.json", "processor_config"),
            ("preprocessor_config", "preprocessor_config.json", "preprocessor_config"),
            ("chat_template", "chat_template.jinja", "chat_template"),
        ):
            src_meta = _find_meta_file(search_dirs, fname)
            if src_meta is None:
                continue
            dst_meta = out_dir / fname
            if src_meta.resolve() != dst_meta.resolve():
                dst_meta.write_bytes(src_meta.read_bytes())
            print(
                f"[rewrite] copied vision metadata {src_meta} -> {dst_meta}",
                flush=True,
            )
            if dst_attr == "processor_config":
                processor_config_file = fname
            elif dst_attr == "preprocessor_config":
                preprocessor_config_file = fname
            else:
                chat_template_file = fname

    # Emit a portable `genai_config.json` matching `model.onnx` IO for direct `onnxruntime-genai` use.
    from litenpu.software.llm.backend.genai import build_genai_config_dict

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
        "prefill_m": int(eff_prefill_m),
        "block_size": eff_target_bs,
        "onchip_io_staging": norm_onchip,
        "internal_tile_blocked": norm_tb,
        "onchip_staged_pkg_count": int(onchip_staged_pkg_count),
        "onchip_staged_m1_pkg_count": int(onchip_staged_m1_pkg_count),
        "onchip_staged_mgt1_pkg_count": int(onchip_staged_mgt1_pkg_count),
        "max_onchip_arena_used_bytes": int(max_onchip_arena_used_bytes),
        "lm_head_dtype": lm_head_dtype,
        "lm_head_offloaded": bool(lm_head_cand is not None),
        "lm_head_last_token_sliced": bool(lm_head_last_token_sliced),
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
        "total_offloaded_projections": len(candidates) + (1 if lm_head_cand is not None else 0),
        "total_fused_islands": len(groups),
        "folded_cast_nodes": int(cast_fold_stats["total"]),
        "folded_cast_breakdown": {
            "identity": int(cast_fold_stats["identity"]),
            "roundtrip": int(cast_fold_stats["roundtrip"]),
            "dedup": int(cast_fold_stats["dedup"]),
        },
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
    if lm_head_slice_note is not None:
        manifest["lm_head_last_token_slice_note"] = lm_head_slice_note
    if resolved_tiers is not None:
        manifest["prefill_m_tiers"] = [int(m) for m in resolved_tiers]
    if enable_wrapper_fusion and wrapper_fusion_stats is not None:
        manifest["wrapper_fusion_enabled"] = True
        manifest["wrapper_fusion_version"] = int(WRAPPER_FUSION_VERSION)
        manifest["wrapper_fusion_stats"] = wrapper_fusion_stats
    if out_fmt == "epcontext":
        manifest["output_format"] = "epcontext"
        manifest["ep_embed_mode"] = int(embed_mode_norm)
    if record_calib_meta:
        manifest["w4_quant_calibration"] = summarize_w4_accuracy_records(
            quant_acc_records,
            block_size=eff_target_bs,
            scheme=eff_scheme,
            calib_requested=str(w4_calib).strip().lower(),
            calib_effective=eff_calib_mode,
        )
    if embed_tokens_model is not None:
        manifest["embed_tokens_model"] = embed_tokens_model
    if vision_encoder_model is not None:
        manifest["vision_encoder_model"] = vision_encoder_model
    if processor_config_file is not None:
        manifest["processor_config"] = processor_config_file
    if preprocessor_config_file is not None:
        manifest["preprocessor_config"] = preprocessor_config_file
    if chat_template_file is not None:
        manifest["chat_template"] = chat_template_file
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
    p.add_argument(
        "--prefill-m-tiers",
        type=str,
        default=None,
        help=(
            "Opt-in comma-separated sorted prefill M tiers (recommended for production multi-length "
            "LLM serving: --prefill-m-tiers 8,16,32 or 1,8,16,32; default cap <=4 total tiers "
            "including M=1; unset preserves legacy single --prefill-m export)."
        ),
    )
    p.add_argument(
        "--allow-more-tiers",
        action="store_true",
        default=False,
        help="Allow >4 total M-tiers with --prefill-m-tiers (up to hard limit 8).",
    )
    p.add_argument(
        "--enable-wrapper-fusion",
        dest="enable_wrapper_fusion",
        action="store_true",
        help="Enable adapter-local per-island wrapper fusion attribute emission (default: enabled).",
    )
    p.add_argument(
        "--no-wrapper-fusion",
        "--disable-wrapper-fusion",
        dest="enable_wrapper_fusion",
        action="store_false",
        help="Disable adapter-local per-island wrapper fusion attribute emission.",
    )
    p.add_argument(
        "--onchip-io-staging",
        choices=ONCHIP_IO_STAGING_MODES,
        default="force_m1",
        help=(
            "ONCHIP scratchpad graph-IO staging policy for compiled islands: "
            "force_m1 (default, stage M=1 and M>1 inputs when ONCHIP arena fits), "
            "auto (stage M>1 inputs only), or off (disable ONCHIP IO staging)."
        ),
    )
    p.add_argument(
        "--internal-tile-blocked",
        choices=INTERNAL_TILE_BLOCKED_MODES,
        default="auto",
        help="Internal tile-blocked activation layout policy: auto (default) or off.",
    )
    p.add_argument(
        "--block-size",
        type=int,
        choices=LOWBIT_GROUP_SIZES,
        default=32,
        help=(
            "Target W4A8 group size in {16, 32, 64, 128} (must be a multiple of hardware tile_k; "
            "default: 32; passing 64 or 128 re-quantizes MatMulNBits and dense weights to that block_size)."
        ),
    )
    p.add_argument(
        "--w4-calib",
        choices=SUPPORTED_W4_CALIB_MODES,
        default="auto",
        help=(
            "Vectorized W4 weight calibration mode: auto (minmax for <=32, awq_mse/mse for >=64), "
            "minmax, mse, or awq_mse (default: auto)."
        ),
    )
    p.add_argument(
        "--w4-scheme",
        choices=SUPPORTED_W4_SCHEMES,
        default="asym",
        help="W4 per-group quantization scheme: asym (UINT4 per-group zp) or sym (zp=8) (default: asym).",
    )
    p.add_argument(
        "--reblock-nbits",
        action="store_true",
        default=False,
        help="Force re-quantization of pre-quantized ONNX MatMulNBits nodes to --block-size even when --block-size is 32.",
    )
    p.add_argument(
        "--lm-head-dtype",
        choices=("keep", "w4"),
        default="keep",
        help=(
            "LM head mode: keep existing host node untouched (`keep`, default), or compile the LM head "
            "as a pure-HW W4A8 NPU island (`w4`: quantizes dense FP16/FP32 weights, or offloads an existing "
            "MatMulNBits LM head with its prepacked weights and per-token unit output scaling)."
        ),
    )
    p.add_argument(
        "--slice-lm-head-last-token",
        "--lm-head-last-token",
        dest="slice_lm_head_last_token",
        action="store_true",
        help=(
            "When --lm-head-dtype keep, insert a last-token Slice ([B, S, H] -> [B, 1, H]) before "
            "the retained host lm_head (hoisting past sole-consumer final norm/Cast when safe) to "
            "eliminate wasted prefill lm_head work (default: enabled; skipped automatically if "
            "num_logits_to_keep or a pre-lm_head sequence-axis Slice/Gather already exists)."
        ),
    )
    p.add_argument(
        "--no-slice-lm-head-last-token",
        dest="slice_lm_head_last_token",
        action="store_false",
        help="Disable automatic last-token Slice insertion before retained host lm_head.",
    )
    p.set_defaults(enable_wrapper_fusion=True, slice_lm_head_last_token=True)
    p.add_argument("--max-offload-out-features", type=int, default=65536, help="Exclude projections with N >= limit (LM head guard).")
    p.add_argument("--calib-prompts", type=int, default=6, help="Number of ORT tap calibration prompts (default: 6).")
    p.add_argument("--max-calib-tokens", type=int, default=64, help="Max tokens per calibration prompt (default: 64).")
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
    p.add_argument(
        "--output-format",
        choices=_ep_context.OUTPUT_FORMATS,
        default=_ep_context.DEFAULT_OUTPUT_FORMAT,
        help="Subgraph output format: custom_op (default) or epcontext (standard com.microsoft::EPContext).",
    )
    p.add_argument(
        "--ep-embed-mode",
        type=int,
        choices=(0, 1),
        default=0,
        help="EPContext payload mode when --output-format=epcontext: 0=relative sidecar (default for LLM bundles), 1=embedded raw bytes.",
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
        prefill_m_tiers=args.prefill_m_tiers,
        allow_more_tiers=args.allow_more_tiers,
        enable_wrapper_fusion=args.enable_wrapper_fusion,
        onchip_io_staging=args.onchip_io_staging,
        internal_tile_blocked=args.internal_tile_blocked,
        block_size=args.block_size,
        w4_calib=args.w4_calib,
        w4_scheme=args.w4_scheme,
        reblock_nbits=args.reblock_nbits,
        lm_head_dtype=args.lm_head_dtype,
        slice_lm_head_last_token=args.slice_lm_head_last_token,
        max_offload_out_features=args.max_offload_out_features,
        max_calib_prompts=args.calib_prompts,
        max_calib_tokens=args.max_calib_tokens,
        tokenizer_dir=tok_dir,
        workers=args.workers,
        repo_id=args.hf_repo,
        parallel_profile=args.parallel_profile,
        num_cores=args.num_cores,
        hw_dir=args.hw_dir,
        output_format=args.output_format,
        ep_embed_mode=args.ep_embed_mode,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
