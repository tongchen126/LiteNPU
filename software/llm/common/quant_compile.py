#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""W4/INT8 weight quantization, nibble packing, M-tier & v6 `.pkg.bin` island compilation.

Shared compilation & quantization primitives for `software/llm/` exporters,
rewriters, and hardware parity verification:
  * Preserves exact 0-ULP math, signatures, and frozen G-04 Multi-M Tier and
    per-island wrapper fusion contracts.
  * Acyclic DAG: depends only on `litenpu.adapters`, `litenpu.common`,
    `litenpu.compiler`, `.telemetry`, `numpy`, and `onnx` (zero imports from
    `software/llm/model`, `software/llm/backend`, `software/llm/frontend`,
    `targets/`, or legacy flat `software/llm/*.py`).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence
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
    MAX_PARALLEL_SHARDS_HARD_LIMIT,
    OUT_MAP_SLICE_AXIS,
    OUT_MAP_WHOLE,
    PARALLEL_MODE_TENSOR_SHARD,
    ShardOutputBinding,
    encode_sharded_subgraph_attrs,
)
from litenpu.common import DType, HWFeature, HardwareConfig, LOWBIT_GROUP_SIZES
from litenpu.compiler import plan_builder as pb
from litenpu.compiler import plan_payload as pp
from litenpu.compiler import plan_schema as ps

from .telemetry import validate_relative_pkg_path


DEFAULT_HF_ENDPOINT = "https://modelscope.cn/models"
UNIT_INPUT_SCALE = float(1.0 / 127.0)

# --------------------------------------------------------------------------- #
# G-04 Frozen Multi-M Tier & Per-Island Wrapper Fusion Contract Constants     #
# --------------------------------------------------------------------------- #

G04_ATTRS_CONTRACT_VERSION = 1
DEFAULT_MAX_M_TIERS = 4  # Total tiers including base decode M=1 (e.g. {1, 8, 16, 32}).
HARD_MAX_M_TIERS = 8     # Hard cap even when --allow-more-tiers is explicitly passed.

WRAPPER_FUSION_VERSION = 1
WRAPPER_NORM_NONE = 0
WRAPPER_NORM_PER_TOKEN_ABSMAX = 1
WRAPPER_DENORM_NONE = 0
WRAPPER_DENORM_PER_TOKEN_ALPHA = 1
WRAPPER_BIAS_ORDER_NONE = 0
WRAPPER_BIAS_ORDER_BEFORE_CAST = 1
WRAPPER_BIAS_ORDER_AFTER_CAST = 2
WRAPPER_CAST_NONE = 0
WRAPPER_CAST_MIXED = -1
WRAPPER_SUPPORTED_CAST_DTYPES: tuple[int, ...] = (int(onnx.TensorProto.FLOAT16),)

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

SUPPORTED_W4_SCHEMES: tuple[str, ...] = ("asym", "sym")
SUPPORTED_W4_CALIB_MODES: tuple[str, ...] = ("auto", "minmax", "mse", "awq_mse")

W4ProjectionSpec = tuple[str, np.ndarray, np.ndarray, np.ndarray | None, int, int, int, float]


# --------------------------------------------------------------------------- #
# Hub Download Helper                                                         #
# --------------------------------------------------------------------------- #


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
# W4A8 Group Quantization, Nibble Packing & Calibration                       #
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
    b_pack: np.ndarray,
    scales: np.ndarray,
    zp: np.ndarray,
    n_dim: int,
    k_dim: int,
    block_size: int = 32,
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


def validate_w4_hw_support(
    hw_cfg: HardwareConfig,
    *,
    hw_dir: Path | str | None = None,
) -> None:
    """Fail fast when target hardware lacks `HWFeature.LOWBIT` / 4-bit weight support."""
    feat_mask = int(hw_cfg.features)
    has_lowbit = bool(feat_mask & int(HWFeature.LOWBIT))
    dtypes = tuple(hw_cfg.supported_dtypes)
    has_w4_dtype = (DType.UINT4 in dtypes) or (DType.INT4 in dtypes)
    if has_lowbit and has_w4_dtype:
        return
    hw_label = ""
    if hw_dir is not None:
        hw_p = Path(hw_dir)
        if hw_p.is_absolute():
            try:
                hw_disp = str(hw_p.relative_to(Path.cwd()))
            except ValueError:
                hw_disp = hw_p.name
        else:
            hw_disp = str(hw_p)
        hw_label = f" (hw_dir='{hw_disp}')"
    feat_obj = HWFeature(feat_mask)
    dtype_names = [dt.name for dt in dtypes]
    raise ValueError(
        f"Target hardware{hw_label} does not support W4A8 LLM export: "
        f"features={feat_obj!r} (mask=0x{feat_mask:x}), supported_dtypes={dtype_names}. "
        "W4A8 LLM export requires HWFeature.LOWBIT (INT4/UINT4 weight support, e.g. "
        "--features FULL or VIT+LOWBIT, such as build/demo_pcie_xcku5p_16_2_FULL_200M "
        "or build/rk_xcku5p_mig_pcie_full_2c_200m)."
    )


def validate_w4_block_size(
    block_size: int,
    hw_cfg: HardwareConfig | None = None,
    *,
    k_dim: int | None = None,
    label: str | None = None,
) -> int:
    """Validate W4A8 group `block_size` against `LOWBIT_GROUP_SIZES`, `hw_cfg.tile_k`, and `K`."""
    if isinstance(block_size, bool) or not isinstance(block_size, (int, np.integer)):
        raise ValueError(f"block_size must be an integer, got {block_size!r}.")
    bs = int(block_size)
    if bs <= 0 or bs not in LOWBIT_GROUP_SIZES:
        raise ValueError(
            f"Unsupported block_size={bs}; expected one of {LOWBIT_GROUP_SIZES}."
        )
    if hw_cfg is not None:
        tk = int(hw_cfg.tile_k)
        if tk <= 0 or bs < tk or (bs % tk) != 0:
            supported_for_hw = tuple(g for g in LOWBIT_GROUP_SIZES if g >= tk and (g % tk) == 0)
            raise ValueError(
                f"block_size={bs} is incompatible with hardware tile_k={tk}; "
                f"expected one of {supported_for_hw}."
            )
    if k_dim is not None:
        kd = int(k_dim)
        if kd <= 0 or (kd % bs) != 0:
            ctx_s = f" for '{label}'" if label else ""
            raise ValueError(
                f"Weight K={kd}{ctx_s} is not divisible by block_size={bs}."
            )
    return bs


def resolve_w4_calib_mode(
    calib: str,
    block_size: int,
    *,
    has_act_rms: bool = False,
) -> str:
    """Resolve `calib='auto'` into a concrete mode (`minmax` for <=32, `awq_mse`/`mse` for >=64)."""
    mode = str(calib).strip().lower()
    if mode not in SUPPORTED_W4_CALIB_MODES:
        raise ValueError(
            f"Unsupported w4_calib={calib!r}; expected one of {SUPPORTED_W4_CALIB_MODES}."
        )
    if mode == "auto":
        if int(block_size) <= 32:
            return "minmax"
        return "awq_mse" if has_act_rms else "mse"
    if mode == "awq_mse" and not has_act_rms:
        return "mse"
    return mode


def quantize_w4_group_calibrated(
    w_nk: np.ndarray,
    block_size: int = 32,
    *,
    scheme: str = "asym",
    calib: str = "auto",
    act_rms: np.ndarray | None = None,
    clip_steps: int = 10,
    clip_min_ratio: float = 0.55,
    row_chunk: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy vectorized per-group W4 quantization with MSE / AWQ-MSE clipping.

    Returns `(b_pack_u8 [N, n_blocks, block_size // 2], scales_f32 [N * n_blocks], zp_u8 [N * n_blocks])`
    compatible with ONNX `MatMulNBits` (`bits=4`) and LiteNPU hardware `UINT4` `GROUP_QUANT`.
    When `scheme='asym'` and `calib` resolves to `'minmax'` (the default for `block_size=32`),
    delegates directly to `quantize_w4_group_asym` for 100% bit-exact legacy parity.
    """
    w_arr = np.asarray(w_nk, dtype=np.float32)
    if w_arr.ndim != 2:
        raise ValueError(f"Expected 2D [N, K] weight matrix, got shape {w_arr.shape}.")
    n_dim, k_dim = int(w_arr.shape[0]), int(w_arr.shape[1])
    bs = validate_w4_block_size(block_size, k_dim=k_dim)
    sch = str(scheme).strip().lower()
    if sch not in SUPPORTED_W4_SCHEMES:
        raise ValueError(
            f"Unsupported w4_scheme={scheme!r}; expected one of {SUPPORTED_W4_SCHEMES}."
        )

    act_w_grp: np.ndarray | None = None
    if act_rms is not None:
        act_v = np.asarray(act_rms, dtype=np.float32).reshape(-1)
        if act_v.size != k_dim:
            raise ValueError(f"act_rms length {act_v.size} != weight K={k_dim}.")
        act_abs = np.abs(act_v)
        floor = max(float(np.mean(act_abs)) * 1e-3, 1e-6)
        act_w_grp = np.maximum(act_abs, np.float32(floor)).reshape(1, k_dim // bs, bs)

    eff_calib = resolve_w4_calib_mode(calib, bs, has_act_rms=(act_w_grp is not None))
    if sch == "asym" and eff_calib == "minmax":
        return quantize_w4_group_asym(w_arr, block_size=bs)

    n_blocks = k_dim // bs
    if eff_calib == "minmax":
        w_grp = w_arr.reshape(n_dim, n_blocks, bs)
        amax = np.max(np.abs(w_grp), axis=2)
        scales = np.maximum(amax / np.float32(7.0), np.float32(1e-6)).astype(np.float32)
        q = np.clip(
            np.round(w_grp / scales[:, :, None]) + np.float32(8.0), 0.0, 15.0
        ).astype(np.uint8)
        pairs = q.reshape(n_dim, k_dim // 2, 2)
        packed = (pairs[:, :, 0] | (pairs[:, :, 1] << 4)).astype(np.uint8)
        zp = np.full((n_dim * n_blocks,), 8, dtype=np.uint8)
        return packed.reshape(n_dim, n_blocks, bs // 2), scales.reshape(-1), zp

    n_steps = max(2, int(clip_steps))
    min_r = float(clip_min_ratio)
    if not (0.2 <= min_r < 1.0):
        raise ValueError(f"clip_min_ratio must be in [0.2, 1.0), got {clip_min_ratio!r}.")
    ratios = np.linspace(1.0, min_r, num=n_steps, dtype=np.float32)
    chunk_n = max(1, int(row_chunk))

    out_packed = np.empty((n_dim, n_blocks, bs // 2), dtype=np.uint8)
    out_scales = np.empty((n_dim, n_blocks), dtype=np.float32)
    out_zp = np.empty((n_dim, n_blocks), dtype=np.uint8)
    use_act_w = (eff_calib == "awq_mse") and (act_w_grp is not None)

    for r0 in range(0, n_dim, chunk_n):
        r1 = min(n_dim, r0 + chunk_n)
        rows = r1 - r0
        w_c = w_arr[r0:r1].reshape(rows, n_blocks, bs)
        best_err = np.full((rows, n_blocks), np.inf, dtype=np.float32)
        best_sc = np.empty((rows, n_blocks), dtype=np.float32)
        best_zp = np.empty((rows, n_blocks), dtype=np.uint8)
        best_q = np.empty((rows, n_blocks, bs), dtype=np.uint8)

        if sch == "asym":
            w_min = np.min(w_c, axis=2)
            w_max = np.max(w_c, axis=2)
            mid = np.float32(0.5) * (w_max + w_min)
            half = np.float32(0.5) * (w_max - w_min)
            for ratio in ratios:
                lo = np.minimum(mid - ratio * half, np.float32(0.0))
                hi = np.maximum(mid + ratio * half, np.float32(0.0))
                span = np.maximum(hi - lo, np.float32(1e-6))
                sc = (span / np.float32(15.0)).astype(np.float32)
                zp_f = np.clip(np.round(-lo / sc), 0.0, 15.0).astype(np.float32)
                q_f = np.clip(np.round(w_c / sc[:, :, None]) + zp_f[:, :, None], 0.0, 15.0)
                diff = w_c - (q_f - zp_f[:, :, None]) * sc[:, :, None]
                if use_act_w:
                    assert act_w_grp is not None
                    diff = diff * act_w_grp
                err = np.mean(diff * diff, axis=2)
                better = err < best_err
                if np.any(better):
                    best_err = np.where(better, err, best_err)
                    best_sc = np.where(better, sc, best_sc)
                    best_zp = np.where(better, zp_f.astype(np.uint8), best_zp)
                    best_q = np.where(better[:, :, None], q_f.astype(np.uint8), best_q)
        else:
            amax = np.max(np.abs(w_c), axis=2)
            for ratio in ratios:
                sc = np.maximum((ratio * amax) / np.float32(7.0), np.float32(1e-6)).astype(np.float32)
                q_f = np.clip(np.round(w_c / sc[:, :, None]) + np.float32(8.0), 0.0, 15.0)
                diff = w_c - (q_f - np.float32(8.0)) * sc[:, :, None]
                if use_act_w:
                    assert act_w_grp is not None
                    diff = diff * act_w_grp
                err = np.mean(diff * diff, axis=2)
                better = err < best_err
                if np.any(better):
                    best_err = np.where(better, err, best_err)
                    best_sc = np.where(better, sc, best_sc)
                    best_q = np.where(better[:, :, None], q_f.astype(np.uint8), best_q)
            best_zp.fill(np.uint8(8))

        pairs = best_q.reshape(rows, k_dim // 2, 2)
        out_packed[r0:r1] = (pairs[:, :, 0] | (pairs[:, :, 1] << 4)).reshape(rows, n_blocks, bs // 2)
        out_scales[r0:r1] = best_sc
        out_zp[r0:r1] = best_zp

    return out_packed, out_scales.reshape(-1), out_zp.reshape(-1)


def evaluate_w4_quant_accuracy(
    w_ref_nk: np.ndarray,
    b_pack: np.ndarray,
    scales: np.ndarray,
    zp: np.ndarray,
    block_size: int,
    *,
    x_samples: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute vectorized weight (and optional activation-output) cosine similarity & rel-RMSE."""
    w_ref = np.asarray(w_ref_nk, dtype=np.float32)
    n_dim, k_dim = int(w_ref.shape[0]), int(w_ref.shape[1])
    w_hat = dequant_w4_group_asym(b_pack, scales, zp, n_dim, k_dim, int(block_size))
    r64 = w_ref.astype(np.float64, copy=False).reshape(-1)
    h64 = w_hat.astype(np.float64, copy=False).reshape(-1)
    rn = float(np.linalg.norm(r64))
    hn = float(np.linalg.norm(h64))
    diff_n = float(np.linalg.norm(r64 - h64))
    out: dict[str, float] = {
        "weight_cos_sim": float(np.dot(r64, h64) / (rn * hn + 1e-12)),
        "weight_rel_rmse": float(diff_n / (rn + 1e-12)),
    }
    if x_samples is not None:
        x32 = np.asarray(x_samples, dtype=np.float32).reshape(-1, k_dim)
        y_ref = (x32 @ w_ref.T).astype(np.float64).reshape(-1)
        y_hat = (x32 @ w_hat.T).astype(np.float64).reshape(-1)
        yrn = float(np.linalg.norm(y_ref))
        yhn = float(np.linalg.norm(y_hat))
        out["output_cos_sim"] = float(np.dot(y_ref, y_hat) / (yrn * yhn + 1e-12))
        out["output_rel_rmse"] = float(np.linalg.norm(y_ref - y_hat) / (yrn + 1e-12))
    return out


def summarize_w4_accuracy_records(
    records: Sequence[dict[str, float]],
    *,
    block_size: int,
    scheme: str,
    calib_requested: str,
    calib_effective: str,
) -> dict[str, Any]:
    """Aggregate per-projection W4 quantization accuracy metrics for manifest reporting."""
    summary: dict[str, Any] = {
        "block_size": int(block_size),
        "scheme": str(scheme),
        "calib_requested": str(calib_requested),
        "calib_effective": str(calib_effective),
        "quantized_projections": len(records),
    }
    if records:
        w_cos = [float(r["weight_cos_sim"]) for r in records]
        w_rmse = [float(r["weight_rel_rmse"]) for r in records]
        summary["min_weight_cos_sim"] = round(min(w_cos), 6)
        summary["mean_weight_cos_sim"] = round(sum(w_cos) / len(w_cos), 6)
        summary["max_weight_rel_rmse"] = round(max(w_rmse), 6)
        summary["mean_weight_rel_rmse"] = round(sum(w_rmse) / len(w_rmse), 6)
    return summary


def unit_output_scale(arr: np.ndarray) -> float:
    """Calibrate symmetric INT8 output scale for unit-normalized linear output."""
    abs_v = np.abs(arr.astype(np.float32)).reshape(-1)
    if abs_v.size == 0:
        return 1e-3
    p9995 = float(np.percentile(abs_v, 99.95))
    vmax = float(np.max(abs_v))
    clip_v = min(vmax, max(p9995 * 1.15, vmax * 0.85))
    return max(clip_v / 127.0, 1e-6)


# --------------------------------------------------------------------------- #
# Pure-HW v6 Island Compilation, M-Tiers & Multi-Core Projection Sharding     #
# --------------------------------------------------------------------------- #


def assert_pure_hw_package(res: pb.V6CompileResult, label: str) -> dict[str, int]:
    """Assert 100% HW_ACCELERATED compilation and extract compact v6 package stats."""
    non_hw = [s for s in res.plan.steps if int(s.kind) != int(ps.StepKind.COMPUTE_HW)]
    if non_hw:
        raise RuntimeError(
            f"Compiled island '{label}' contains {len(non_hw)} non-HW step(s); "
            f"expected 100% HW_ACCELERATED."
        )
    w_bytes = int(res.plan.buffers[1].size) if len(res.plan.buffers) > 1 else 0
    e_bytes = int(res.plan.buffers[2].size) if len(res.plan.buffers) > 2 else 0
    onchip_meta = (res.metadata or {}).get("onchip_staging") or {}
    staged_roots = onchip_meta.get("staged_roots") or ()
    return {
        "steps": len(res.plan.steps),
        "templates": int(res.stats.template_count),
        "relocs": int(res.stats.reloc_count),
        "pkg_bytes": len(res.pkg_bytes),
        "vram_1x_bytes": w_bytes + e_bytes,
        "onchip_staging_steps": int(onchip_meta.get("staging_step_count", 0)),
        "onchip_staged_tensors": int(len(staged_roots)),
        "onchip_arena_used_bytes": int(onchip_meta.get("total_onchip_bytes", 0)),
    }


def compile_island_worker(
    args: (
        tuple[bytes, HardwareConfig, str, str]
        | tuple[bytes, HardwareConfig, str, str, str, str]
    ),
) -> dict[str, int]:
    """Process-pool worker compiling one ONNX island into a validated v6 `.pkg.bin`."""
    if len(args) == 4:
        onnx_bytes, hw_cfg, out_path_str, label = args
        norm_onchip = pp.parse_onchip_io_staging_mode("off")
        norm_tb = pp.parse_internal_tile_blocked_mode("auto")
    elif len(args) == 6:
        onnx_bytes, hw_cfg, out_path_str, label, raw_onchip, raw_tb = args
        norm_onchip = pp.parse_onchip_io_staging_mode(raw_onchip)
        norm_tb = pp.parse_internal_tile_blocked_mode(raw_tb)
    else:
        raise ValueError(
            f"compile_island_worker expected 4-tuple or 6-tuple args, got length {len(args)}."
        )
    model = onnx.load_from_string(onnx_bytes)
    res = pb.compile_onnx_to_v6_package(
        model,
        hw_config=hw_cfg,
        output_pkg_path=out_path_str,
        onchip_io_staging=norm_onchip,
        internal_tile_blocked=norm_tb,
    )
    return assert_pure_hw_package(res, label)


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
    return helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)],
    )


def parse_prefill_m_tiers(
    raw: str | Sequence[int] | None,
    *,
    allow_more_tiers: bool = False,
) -> tuple[int, ...] | None:
    """Parse & validate opt-in `--prefill-m-tiers` (strictly sorted positive unique ints)."""
    if raw is None:
        return None
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            raise ValueError("prefill_m_tiers must not be empty.")
        vals: list[int] = []
        for tok in (t.strip() for t in stripped.split(",")):
            if not tok:
                raise ValueError(f"Empty tier entry in prefill_m_tiers={raw!r}.")
            try:
                vals.append(int(tok, 10))
            except ValueError as exc:
                raise ValueError(
                    f"Invalid integer {tok!r} in prefill_m_tiers={raw!r}."
                ) from exc
    else:
        if isinstance(raw, (bytes, bytearray)):
            raise ValueError("prefill_m_tiers must be a comma-separated string or sequence of ints.")
        vals = []
        for item in raw:
            if isinstance(item, bool) or not isinstance(item, (int, np.integer)):
                raise ValueError(f"Invalid tier entry {item!r}; expected positive int.")
            vals.append(int(item))
        if not vals:
            raise ValueError("prefill_m_tiers must not be empty.")

    for v in vals:
        if v <= 0:
            raise ValueError(f"prefill_m_tiers entries must be positive ints, got {vals!r}.")
    for a, b in zip(vals, vals[1:]):
        if a >= b:
            raise ValueError(
                f"prefill_m_tiers must be strictly sorted unique ascending ints, got {vals!r}."
            )

    prefill_only = tuple(v for v in vals if v > 1)
    if not prefill_only:
        raise ValueError(
            "prefill_m_tiers must include at least one prefill tier M >= 2 "
            "(use --prefill-m 1 for decode-only export)."
        )

    total_tiers = 1 + len(prefill_only)
    if total_tiers > HARD_MAX_M_TIERS:
        raise ValueError(
            f"Requested {total_tiers} total M-tiers ({(1, *prefill_only)}) exceeds hard limit "
            f"{HARD_MAX_M_TIERS}."
        )
    if not allow_more_tiers and total_tiers > DEFAULT_MAX_M_TIERS:
        raise ValueError(
            f"Requested {total_tiers} total M-tiers ({(1, *prefill_only)}) exceeds default cap "
            f"<= {DEFAULT_MAX_M_TIERS} tiers (e.g. 8,16,32 -> {{1, 8, 16, 32}}); "
            f"pass --allow-more-tiers to override (up to {HARD_MAX_M_TIERS})."
        )
    return prefill_only


def build_llm_island_subgraph_attrs(
    shard_files: Sequence[tuple[str, str]],
    shard_bindings: Sequence[Sequence[ShardOutputBinding]],
    *,
    strip_batch_enable: bool = True,
    batch_split_max_chunk: int = MAX_BATCH_SUBMIT_ITEMS_HARD_LIMIT,
    prefill_m_tiers: Sequence[int] | None = None,
    shard_tier_files: Sequence[Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Build canonical `LiteNPUSubgraph` node attributes for a 1-shard or N-shard W4A8 island."""
    tiers_list: list[int] | None = None
    norm_shard_tiers: list[list[str]] | None = None
    if prefill_m_tiers is not None:
        tiers_list = [int(m) for m in prefill_m_tiers]
        if not tiers_list or any(m < 2 for m in tiers_list):
            raise ValueError(f"prefill_m_tiers must be non-empty ints >= 2, got {tiers_list!r}.")
        for a, b in zip(tiers_list, tiers_list[1:]):
            if a >= b:
                raise ValueError(f"prefill_m_tiers must be strictly ascending, got {tiers_list!r}.")
        if shard_tier_files is None or len(shard_tier_files) != len(shard_files):
            raise ValueError(
                "shard_tier_files must match shard_files length when prefill_m_tiers is set."
            )
        norm_shard_tiers = []
        for s_i, t_files in enumerate(shard_tier_files):
            if len(t_files) != len(tiers_list):
                raise ValueError(
                    f"shard {s_i} tier path count {len(t_files)} != len(prefill_m_tiers) {len(tiers_list)}."
                )
            norm_shard_tiers.append([validate_relative_pkg_path(str(p)) for p in t_files])

    if len(shard_files) == 1:
        m1_file, mp_file = shard_files[0]
        attrs: dict[str, Any] = {
            "fallback_policy": "disabled",
            "litenpu_pkg_path": validate_relative_pkg_path(str(m1_file)) if tiers_list is not None else str(m1_file),
            "strip_batch_enable": 1 if strip_batch_enable else 0,
            "batch_split_max_chunk": int(batch_split_max_chunk),
        }
        if mp_file:
            attrs["litenpu_pkg_prefill_path"] = (
                validate_relative_pkg_path(str(mp_file)) if tiers_list is not None else str(mp_file)
            )
        if tiers_list is not None and norm_shard_tiers is not None:
            attrs["prefill_m_tiers"] = list(tiers_list)
            attrs["litenpu_pkg_tier_paths"] = list(norm_shard_tiers[0])
            for t_i, t_path in enumerate(norm_shard_tiers[0]):
                attrs[f"litenpu_pkg_tier_{t_i}_path"] = t_path
        return attrs

    attrs = {"fallback_policy": "disabled"}
    for s_i, (m1_file, mp_file) in enumerate(shard_files):
        attrs[f"shard_{s_i}_pkg_path"] = (
            validate_relative_pkg_path(str(m1_file)) if tiers_list is not None else str(m1_file)
        )
        if mp_file:
            attrs[f"shard_{s_i}_prefill_path"] = (
                validate_relative_pkg_path(str(mp_file)) if tiers_list is not None else str(mp_file)
            )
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
    if tiers_list is not None and norm_shard_tiers is not None:
        attrs["prefill_m_tiers"] = list(tiers_list)
        for s_i, t_paths in enumerate(norm_shard_tiers):
            attrs[f"shard_{s_i}_tier_paths"] = list(t_paths)
            for t_i, t_path in enumerate(t_paths):
                attrs[f"shard_{s_i}_tier_{t_i}_path"] = t_path
    return attrs


def _w4_island_limits(tile_n: int) -> tuple[int, int]:
    """Return `(max_shard_tiles, max_shard_out_channels)` for v6 W4A8 linear islands."""
    tn = max(1, int(tile_n))
    max_step_tiles = max(1, int(ps.LP_MAX_TEMPLATE_BYTES) // int(ps.LP_HW_TILE_DESC_BYTES))
    max_tiles = min(int(ps.LP_MAX_TEMPLATES), max(1, int(ps.LP_MAX_RELOCS) // 4))
    max_chunks = max(1, min(0xFFFF // tn, int(max_step_tiles), int(max_tiles)))
    return max_chunks, max_chunks * tn


def _w4_island_min_shards(
    projections: Sequence[W4ProjectionSpec],
    *,
    tile_n: int,
) -> int:
    """Minimum tensor-shard count so every shard fits v6 u16 out_c + template/reloc limits."""
    if not projections:
        return 1
    tn = max(1, int(tile_n))
    max_chunks, _ = _w4_island_limits(tn)
    total_chunks = sum(max(1, (int(p[4]) + tn - 1) // tn) for p in projections)
    return max(1, (total_chunks + max_chunks - 1) // max_chunks)


def build_prepacked_w4_island_onnx(
    m_rows: int,
    in_dim: int,
    projections: list[W4ProjectionSpec],
    *,
    graph_name: str = "linear_w4_rewrite",
) -> onnx.ModelProto:
    """Build a pure-linear 1-homogeneous W4A8 `MatMulNBits` island from prepacked weights."""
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
        inits.extend(
            [
                numpy_helper.from_array(np.ascontiguousarray(b_pack, dtype=np.uint8), f"{out_name}_B"),
                numpy_helper.from_array(np.ascontiguousarray(scales, dtype=np.float32), f"{out_name}_S"),
                numpy_helper.from_array(np.array(float(out_scale), dtype=np.float32), f"{out_name}_sc"),
                numpy_helper.from_array(np.array(0, dtype=np.int8), f"{out_name}_zp"),
            ]
        )
        mm_inputs = ["u_dq", f"{out_name}_B", f"{out_name}_S"]
        if zp_opt is not None:
            inits.append(
                numpy_helper.from_array(np.ascontiguousarray(zp_opt, dtype=np.uint8), f"{out_name}_Z")
            )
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
            helper.make_node(
                "QuantizeLinear",
                [f"{out_name}_mm", f"{out_name}_sc", f"{out_name}_zp"],
                [f"{out_name}_q"],
            )
        )
        nodes.append(
            helper.make_node(
                "DequantizeLinear",
                [f"{out_name}_q", f"{out_name}_sc", f"{out_name}_zp"],
                [out_name],
            )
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
    min_required_shards: int = 1,
) -> list[tuple[list[W4ProjectionSpec], list[ShardOutputBinding]]]:
    """Partition prepacked W4A8 island projections across `<= num_shards` cores at 0-ULP & 1x VRAM."""
    if not projections:
        return []
    unsharded = [(list(projections), [ShardOutputBinding(j, OUT_MAP_WHOLE) for j in range(len(projections))])]
    p_req = max(int(num_shards), max(1, int(min_required_shards)))
    if p_req <= 1:
        return unsharded

    n_dims = [int(p[4]) for p in projections]
    total_n = sum(n_dims)
    k_dim = int(projections[0][5])
    if int(min_required_shards) <= 1 and (
        total_n < int(min_out_channels) or (total_n * k_dim) < int(min_macs)
    ):
        return unsharded
    _, max_shard_channels = _w4_island_limits(tile_n)

    if (
        prefer_sibling_split
        and len(projections) == p_req
        and min(n_dims) > 0
        and float(max(n_dims)) <= 1.25 * float(min(n_dims))
        and max(n_dims) <= max_shard_channels
    ):
        return [
            ([projections[s]], [ShardOutputBinding(s, OUT_MAP_WHOLE)])
            for s in range(len(projections))
        ]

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


def compile_planned_w4_islands_batch(
    islands: Sequence[tuple[str, str, int, list[W4ProjectionSpec]]],
    *,
    pkgs_dir: Path,
    hw_cfg: HardwareConfig,
    par_prof: Any,
    prefill_m: int,
    pool: Any = None,
    prefill_m_tiers: str | Sequence[int] | None = None,
    allow_more_tiers: bool = False,
    onchip_io_staging: str = "force_m1",
    internal_tile_blocked: str = "auto",
) -> list[dict[str, Any]]:
    """Plan shards, compile `{M=1, M=prefill_m}` (or multi-M tier) v6 packages, and assemble attrs/manifests."""
    norm_onchip = pp.parse_onchip_io_staging_mode(onchip_io_staging)
    norm_tb = pp.parse_internal_tile_blocked_mode(internal_tile_blocked)
    resolved_tiers = parse_prefill_m_tiers(prefill_m_tiers, allow_more_tiers=allow_more_tiers)
    shard_target = par_prof.tensor_shard_max_shards if par_prof.tensor_shard_enabled else 1
    max_shards = min(
        MAX_PARALLEL_SHARDS_HARD_LIMIT,
        max(1, int(getattr(par_prof, "max_parallel_shards", MAX_PARALLEL_SHARDS_HARD_LIMIT))),
    )
    strip_batch_enable = bool(par_prof.row_strip_enabled and par_prof.row_strip_batch_across_cores)

    raw_jobs: list[tuple[bytes, HardwareConfig, str, str, str, str]] = []
    planned: list[
        tuple[str, list[tuple[str, str, list[str], list[ShardOutputBinding], int, list[int]]]]
    ] = []
    for island_key, file_stem, in_d, projs_packed in islands:
        min_shards = _w4_island_min_shards(projs_packed, tile_n=hw_cfg.tile_n)
        eff_num_shards = max(1, int(shard_target), int(min_shards))
        if eff_num_shards > max_shards:
            raise ValueError(
                f"Island '{island_key}' requires at least {min_shards} tensor shards to satisfy "
                f"v6 u16 out_c / per-step template limits (tile_n={hw_cfg.tile_n}), but "
                f"max_parallel_shards={max_shards}."
            )
        shard_specs = plan_llm_w4_island_shards(
            projs_packed,
            tile_n=hw_cfg.tile_n,
            num_shards=eff_num_shards,
            min_out_channels=par_prof.tensor_shard_min_out_channels,
            min_macs=par_prof.tensor_shard_min_macs,
            prefer_sibling_split=par_prof.tensor_shard_prefer_sibling_split,
            min_required_shards=min_shards,
        )
        shard_entries: list[tuple[str, str, list[str], list[ShardOutputBinding], int, list[int]]] = []
        if len(shard_specs) == 1:
            m1_file = f"{file_stem}_m1.pkg.bin"
            m1_idx = len(raw_jobs)
            m1_onnx = build_prepacked_w4_island_onnx(1, in_d, shard_specs[0][0], graph_name=f"{file_stem}_m1")
            raw_jobs.append(
                (m1_onnx.SerializeToString(), hw_cfg, str(pkgs_dir / m1_file), m1_file, norm_onchip, norm_tb)
            )
            tier_files: list[str] = []
            mgt1_indices: list[int] = []
            if resolved_tiers is not None:
                for m_val in resolved_tiers:
                    t_file = f"{file_stem}_m{m_val}.pkg.bin"
                    t_onnx = build_prepacked_w4_island_onnx(
                        m_val, in_d, shard_specs[0][0], graph_name=f"{file_stem}_m{m_val}"
                    )
                    mgt1_indices.append(len(raw_jobs))
                    raw_jobs.append(
                        (t_onnx.SerializeToString(), hw_cfg, str(pkgs_dir / t_file), t_file, norm_onchip, norm_tb)
                    )
                    tier_files.append(t_file)
                mp_file = tier_files[-1]
            else:
                mp_file = f"{file_stem}_m{prefill_m}.pkg.bin" if prefill_m > 1 else ""
                if prefill_m > 1:
                    mp_onnx = build_prepacked_w4_island_onnx(
                        prefill_m, in_d, shard_specs[0][0], graph_name=f"{file_stem}_m{prefill_m}"
                    )
                    mgt1_indices.append(len(raw_jobs))
                    raw_jobs.append(
                        (mp_onnx.SerializeToString(), hw_cfg, str(pkgs_dir / mp_file), mp_file, norm_onchip, norm_tb)
                    )
            shard_entries.append((m1_file, mp_file, tier_files, shard_specs[0][1], m1_idx, mgt1_indices))
        else:
            for s_i, (s_projs, s_binds) in enumerate(shard_specs):
                m1_file = f"{file_stem}_s{s_i}_m1.pkg.bin"
                m1_idx = len(raw_jobs)
                m1_onnx = build_prepacked_w4_island_onnx(
                    1, in_d, s_projs, graph_name=f"{file_stem}_s{s_i}_m1"
                )
                raw_jobs.append(
                    (m1_onnx.SerializeToString(), hw_cfg, str(pkgs_dir / m1_file), m1_file, norm_onchip, norm_tb)
                )
                tier_files = []
                mgt1_indices = []
                if resolved_tiers is not None:
                    for m_val in resolved_tiers:
                        t_file = f"{file_stem}_s{s_i}_m{m_val}.pkg.bin"
                        t_onnx = build_prepacked_w4_island_onnx(
                            m_val, in_d, s_projs, graph_name=f"{file_stem}_s{s_i}_m{m_val}"
                        )
                        mgt1_indices.append(len(raw_jobs))
                        raw_jobs.append(
                            (t_onnx.SerializeToString(), hw_cfg, str(pkgs_dir / t_file), t_file, norm_onchip, norm_tb)
                        )
                        tier_files.append(t_file)
                    mp_file = tier_files[-1]
                else:
                    mp_file = f"{file_stem}_s{s_i}_m{prefill_m}.pkg.bin" if prefill_m > 1 else ""
                    if prefill_m > 1:
                        mp_onnx = build_prepacked_w4_island_onnx(
                            prefill_m, in_d, s_projs, graph_name=f"{file_stem}_s{s_i}_m{prefill_m}"
                        )
                        mgt1_indices.append(len(raw_jobs))
                        raw_jobs.append(
                            (mp_onnx.SerializeToString(), hw_cfg, str(pkgs_dir / mp_file), mp_file, norm_onchip, norm_tb)
                        )
                shard_entries.append((m1_file, mp_file, tier_files, s_binds, m1_idx, mgt1_indices))
        planned.append((island_key, shard_entries))

    if pool is not None:
        futs = [pool.submit(compile_island_worker, j) for j in raw_jobs]
        res_list = [f.result() for f in futs]
    else:
        res_list = [compile_island_worker(j) for j in raw_jobs]

    compiled_out: list[dict[str, Any]] = []
    for island_key, shard_entries in planned:
        shard_files = [(m1_f, mp_f) for m1_f, mp_f, _tf, _b, _idx, _pidxs in shard_entries]
        shard_binds = [s_b for _m1, _mp, _tf, s_b, _idx, _pidxs in shard_entries]
        shard_tier_files = (
            [t_f for _m1, _mp, t_f, _b, _idx, _pidxs in shard_entries]
            if resolved_tiers is not None
            else None
        )
        attrs = build_llm_island_subgraph_attrs(
            shard_files,
            shard_binds,
            strip_batch_enable=strip_batch_enable,
            batch_split_max_chunk=int(par_prof.batch_split_max_chunk),
            prefill_m_tiers=resolved_tiers,
            shard_tier_files=shard_tier_files,
        )
        isl_staged_m1_pkgs = 0
        isl_staged_mgt1_pkgs = 0
        isl_max_onchip_bytes = 0
        for _m1_f, _mp_f, _tf, _b, m1_idx, mgt1_indices in shard_entries:
            st_m1 = res_list[m1_idx]
            if int(st_m1.get("onchip_staged_tensors", 0)) > 0:
                isl_staged_m1_pkgs += 1
            isl_max_onchip_bytes = max(
                isl_max_onchip_bytes, int(st_m1.get("onchip_arena_used_bytes", 0))
            )
            for p_idx in mgt1_indices:
                st_p = res_list[p_idx]
                if int(st_p.get("onchip_staged_tensors", 0)) > 0:
                    isl_staged_mgt1_pkgs += 1
                isl_max_onchip_bytes = max(
                    isl_max_onchip_bytes, int(st_p.get("onchip_arena_used_bytes", 0))
                )

        if len(shard_entries) == 1:
            m1_file, mp_file, tier_files, _binds, m1_idx, _mgt1_indices = shard_entries[0]
            st_m1 = res_list[m1_idx]
            entry_out: dict[str, Any] = {
                "key": island_key,
                "attrs": attrs,
                "m1_file": m1_file,
                "prefill_file": mp_file,
                "m1_stats": st_m1,
                "shards_manifest": None,
                "num_shards": 1,
                "vram_1x_bytes": int(st_m1["vram_1x_bytes"]),
                "steps": int(st_m1["steps"]),
                "onchip_io_staging": norm_onchip,
                "internal_tile_blocked": norm_tb,
                "onchip_staged_pkg_count": int(isl_staged_m1_pkgs + isl_staged_mgt1_pkgs),
                "onchip_staged_m1_pkg_count": int(isl_staged_m1_pkgs),
                "onchip_staged_mgt1_pkg_count": int(isl_staged_mgt1_pkgs),
                "max_onchip_arena_used_bytes": int(isl_max_onchip_bytes),
            }
            if resolved_tiers is not None:
                entry_out["prefill_m_tiers"] = list(resolved_tiers)
                entry_out["tier_files"] = list(tier_files)
            compiled_out.append(entry_out)
        else:
            shards_manifest: list[dict[str, Any]] = []
            isl_vram = 0
            isl_steps = 0
            isl_m1_staging_steps = 0
            isl_m1_staged_tensors = 0
            isl_m1_max_onchip_bytes = 0
            for s_i, (m1_file, mp_file, tier_files, s_binds, m1_idx, _mgt1_indices) in enumerate(shard_entries):
                st_m1 = res_list[m1_idx]
                isl_vram += int(st_m1["vram_1x_bytes"])
                isl_steps += int(st_m1["steps"])
                isl_m1_staging_steps += int(st_m1.get("onchip_staging_steps", 0))
                isl_m1_staged_tensors += int(st_m1.get("onchip_staged_tensors", 0))
                isl_m1_max_onchip_bytes = max(
                    isl_m1_max_onchip_bytes, int(st_m1.get("onchip_arena_used_bytes", 0))
                )
                shard_rec: dict[str, Any] = {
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
                }
                if resolved_tiers is not None:
                    shard_rec["tier_pkg_paths"] = list(tier_files)
                shards_manifest.append(shard_rec)
            entry_out = {
                "key": island_key,
                "attrs": attrs,
                "m1_file": "",
                "prefill_file": "",
                "m1_stats": {
                    "steps": isl_steps,
                    "vram_1x_bytes": isl_vram,
                    "onchip_staging_steps": isl_m1_staging_steps,
                    "onchip_staged_tensors": isl_m1_staged_tensors,
                    "onchip_arena_used_bytes": isl_m1_max_onchip_bytes,
                },
                "shards_manifest": shards_manifest,
                "num_shards": len(shard_entries),
                "vram_1x_bytes": isl_vram,
                "steps": isl_steps,
                "onchip_io_staging": norm_onchip,
                "internal_tile_blocked": norm_tb,
                "onchip_staged_pkg_count": int(isl_staged_m1_pkgs + isl_staged_mgt1_pkgs),
                "onchip_staged_m1_pkg_count": int(isl_staged_m1_pkgs),
                "onchip_staged_mgt1_pkg_count": int(isl_staged_mgt1_pkgs),
                "max_onchip_arena_used_bytes": int(isl_max_onchip_bytes),
            }
            if resolved_tiers is not None:
                entry_out["prefill_m_tiers"] = list(resolved_tiers)
            compiled_out.append(entry_out)
    return compiled_out


# --------------------------------------------------------------------------- #
# Default-Off Adapter-Local Per-Island Wrapper Fusion Pass (G-04)             #
# --------------------------------------------------------------------------- #


def _node_int_attr(node: onnx.NodeProto, name: str, default: int = 0) -> int:
    for a in node.attribute:
        if a.name == name:
            return int(a.i)
    return int(default)


def _node_ints_attr(node: onnx.NodeProto, name: str) -> list[int] | None:
    for a in node.attribute:
        if a.name == name:
            return [int(v) for v in a.ints]
    return None


def _node_has_attr(node: onnx.NodeProto, name: str) -> bool:
    return any(a.name == name for a in node.attribute)


def _load_const_tensor(
    name: str,
    init_map: Mapping[str, onnx.TensorProto],
    const_node_map: Mapping[str, tuple[int, onnx.NodeProto]],
    base_dir: Path | None,
) -> tuple[np.ndarray, int] | None:
    """Load a constant ONNX initializer or `Constant` node output as `(ndarray, elem_type)`."""
    from onnx import TensorProto, external_data_helper, numpy_helper

    tp = init_map.get(name)
    if tp is not None:
        cp = onnx.TensorProto()
        cp.CopyFrom(tp)
        if cp.data_location == TensorProto.EXTERNAL:
            if base_dir is None:
                return None
            external_data_helper.load_external_data_for_tensor(cp, str(base_dir))
        if cp.data_type == TensorProto.BFLOAT16:
            return None
        return np.asarray(numpy_helper.to_array(cp)), int(cp.data_type)

    c_entry = const_node_map.get(name)
    if c_entry is not None:
        _c_idx, c_nd = c_entry
        for a in c_nd.attribute:
            if a.name == "value" and a.type == onnx.AttributeProto.TENSOR:
                if a.t.data_type == TensorProto.BFLOAT16:
                    return None
                return np.asarray(numpy_helper.to_array(a.t)), int(a.t.data_type)
            if a.name == "value_float" and a.type == onnx.AttributeProto.FLOAT:
                return np.asarray(float(a.f), dtype=np.float32), int(TensorProto.FLOAT)
            if a.name == "value_int" and a.type == onnx.AttributeProto.INT:
                return np.asarray(int(a.i), dtype=np.int64), int(TensorProto.INT64)
            if a.name == "value_ints" and a.type == onnx.AttributeProto.INTS:
                return np.asarray([int(v) for v in a.ints], dtype=np.int64), int(TensorProto.INT64)
    return None


def _const_scalar_f32(
    name: str,
    init_map: Mapping[str, onnx.TensorProto],
    const_node_map: Mapping[str, tuple[int, onnx.NodeProto]],
    base_dir: Path | None,
) -> float | None:
    """Return finite FP32 scalar value if `name` is a 1-element `FLOAT` constant."""
    from onnx import TensorProto

    loaded = _load_const_tensor(name, init_map, const_node_map, base_dir)
    if loaded is None:
        return None
    arr, dt = loaded
    if dt != int(TensorProto.FLOAT) or arr.size != 1:
        return None
    val = float(arr.reshape(-1)[0])
    if not np.isfinite(val):
        return None
    return val


def _const_bias_1d(
    name: str,
    init_map: Mapping[str, onnx.TensorProto],
    const_node_map: Mapping[str, tuple[int, onnx.NodeProto]],
    base_dir: Path | None,
    *,
    allowed_dtypes: tuple[int, ...],
) -> tuple[np.ndarray, int] | None:
    """Return contiguous 1D finite bias array `(arr_1d, elem_type)` for constant 1D/scalar bias."""
    loaded = _load_const_tensor(name, init_map, const_node_map, base_dir)
    if loaded is None:
        return None
    arr, dt = loaded
    if dt not in allowed_dtypes or arr.size == 0:
        return None
    if arr.ndim > 1 and not all(int(d) == 1 for d in arr.shape[:-1]):
        return None
    if not bool(np.isfinite(arr.astype(np.float32)).all()):
        return None
    return np.ascontiguousarray(arr.reshape(-1)), dt


def _is_reduce_max_last_axis(
    node: onnx.NodeProto,
    init_map: Mapping[str, onnx.TensorProto],
    const_node_map: Mapping[str, tuple[int, onnx.NodeProto]],
    base_dir: Path | None,
) -> bool:
    """Check whether `node` is `ReduceMax(..., axes=[-1], keepdims=1)` (opset <18 or >=18)."""
    if node.op_type != "ReduceMax" or len(node.input) not in (1, 2):
        return False
    if _node_int_attr(node, "keepdims", 1) == 0:
        return False
    if len(node.input) == 1:
        axes = _node_ints_attr(node, "axes")
        return axes == [-1]
    loaded = _load_const_tensor(node.input[1], init_map, const_node_map, base_dir)
    if loaded is None:
        return False
    arr, _dt = loaded
    return arr.size == 1 and int(arr.reshape(-1)[0]) == -1


def fuse_litenpu_island_wrappers(
    model_proto: onnx.ModelProto,
    *,
    base_dir: Path | None = None,
    tensor_elem_types: Mapping[str, int] | None = None,
) -> dict[str, int]:
    """Fuse safe, bit-exact per-island wrapper ops into `LiteNPUSubgraph` G-04 attributes."""
    from onnx import TensorProto, helper, numpy_helper

    graph = model_proto.graph
    init_map: dict[str, onnx.TensorProto] = {t.name: t for t in graph.initializer}
    const_node_map: dict[str, tuple[int, onnx.NodeProto]] = {}
    prod_map: dict[str, tuple[int, onnx.NodeProto]] = {}
    cons_map: dict[str, list[tuple[int, onnx.NodeProto]]] = {}

    for idx, nd in enumerate(graph.node):
        for o in nd.output:
            if o:
                prod_map[o] = (idx, nd)
                if nd.op_type == "Constant":
                    const_node_map[o] = (idx, nd)
        for inp in nd.input:
            if inp:
                cons_map.setdefault(inp, []).append((idx, nd))

    graph_out_names = {o.name for o in graph.output if o.name}

    elem_types: dict[str, int] = {}
    for vi in list(graph.input) + list(graph.output) + list(graph.value_info):
        if vi.name and vi.type.HasField("tensor_type") and vi.type.tensor_type.elem_type:
            elem_types[vi.name] = int(vi.type.tensor_type.elem_type)
    for t in graph.initializer:
        if t.name and t.data_type:
            elem_types.setdefault(t.name, int(t.data_type))
    for nd in graph.node:
        if nd.op_type == "Cast" and nd.output and nd.output[0]:
            to_dt = _node_int_attr(nd, "to", 0)
            if to_dt:
                elem_types.setdefault(nd.output[0], to_dt)
    if tensor_elem_types is not None:
        for k, v in tensor_elem_types.items():
            elem_types[str(k)] = int(v)

    def _single_consumer(t_name: str, expected_idx: int) -> bool:
        if not t_name or t_name in graph_out_names:
            return False
        cs = cons_map.get(t_name, ())
        return len(cs) == 1 and cs[0][0] == expected_idx

    stats: dict[str, int] = {
        "fused_islands": 0,
        "removed_nodes": 0,
        "fused_in_casts": 0,
        "fused_in_norms": 0,
        "fused_in_scales": 0,
        "fused_in_biases": 0,
        "fused_out_denorms": 0,
        "fused_out_scales": 0,
        "fused_out_biases": 0,
        "fused_out_casts": 0,
    }

    removed_node_indices: set[int] = set()
    removed_const_inputs: set[str] = set()
    fused_output_vi_updates: dict[str, tuple[str, int]] = {}

    def _match_output_post_ops(
        cur_t: str,
        local_removed: list[int],
        local_consts: list[str],
    ) -> tuple[str, int, int, str | None, np.ndarray | None]:
        out_cast = WRAPPER_CAST_NONE
        bias_order = WRAPPER_BIAS_ORDER_NONE
        bias_name: str | None = None
        bias_arr: np.ndarray | None = None

        def _next_single(t_name: str) -> tuple[int, onnx.NodeProto] | None:
            if not t_name or t_name in graph_out_names:
                return None
            cs = cons_map.get(t_name, ())
            if len(cs) != 1:
                return None
            c_idx, c_nd = cs[0]
            if c_idx in removed_node_indices or c_idx in local_removed:
                return None
            return c_idx, c_nd

        nxt = _next_single(cur_t)
        if nxt is not None and nxt[1].op_type == "Add" and len(nxt[1].input) == 2 and nxt[1].output:
            a_idx, a_nd = nxt
            other = a_nd.input[1] if a_nd.input[0] == cur_t else a_nd.input[0]
            b_res = _const_bias_1d(
                other, init_map, const_node_map, base_dir, allowed_dtypes=(int(TensorProto.FLOAT),)
            )
            if b_res is not None:
                bias_arr = b_res[0]
                bias_name = other
                bias_order = WRAPPER_BIAS_ORDER_BEFORE_CAST
                local_removed.append(a_idx)
                local_consts.append(other)
                cur_t = a_nd.output[0]

        nxt = _next_single(cur_t)
        if nxt is not None and nxt[1].op_type == "Cast" and len(nxt[1].input) == 1 and nxt[1].output:
            c_idx, c_nd = nxt
            to_dt = _node_int_attr(c_nd, "to", 0)
            if to_dt in WRAPPER_SUPPORTED_CAST_DTYPES:
                out_cast = to_dt
                local_removed.append(c_idx)
                cur_t = c_nd.output[0]

        if out_cast != WRAPPER_CAST_NONE and bias_order == WRAPPER_BIAS_ORDER_NONE:
            nxt = _next_single(cur_t)
            if nxt is not None and nxt[1].op_type == "Add" and len(nxt[1].input) == 2 and nxt[1].output:
                a_idx, a_nd = nxt
                other = a_nd.input[1] if a_nd.input[0] == cur_t else a_nd.input[0]
                b_res = _const_bias_1d(
                    other, init_map, const_node_map, base_dir, allowed_dtypes=(out_cast,)
                )
                if b_res is not None:
                    bias_arr = b_res[0]
                    bias_name = other
                    bias_order = WRAPPER_BIAS_ORDER_AFTER_CAST
                    local_removed.append(a_idx)
                    local_consts.append(other)
                    cur_t = a_nd.output[0]

        return cur_t, out_cast, bias_order, bias_name, bias_arr

    for npu_idx, npu_nd in enumerate(graph.node):
        if (
            npu_nd.domain != LITENPU_CUSTOM_OP_DOMAIN
            or npu_nd.op_type != LITENPU_CUSTOM_OP_NAME
            or len(npu_nd.input) != 1
            or len(npu_nd.output) < 1
            or _node_has_attr(npu_nd, "wrapper_fusion_version")
        ):
            continue

        num_outs = len(npu_nd.output)
        local_removed: list[int] = []
        local_consts: list[str] = []

        new_in_name = npu_nd.input[0]
        new_out_names = list(npu_nd.output)

        in_cast = WRAPPER_CAST_NONE
        in_norm_mode = WRAPPER_NORM_NONE
        in_norm_eps: float | None = None
        in_scale: float | None = None
        in_bias_name: str | None = None
        in_bias_arr: np.ndarray | None = None

        out_denorm_mode = WRAPPER_DENORM_NONE
        out_scales: list[float | None] = [None] * num_outs
        out_casts: list[int] = [WRAPPER_CAST_NONE] * num_outs
        out_bias_orders: list[int] = [WRAPPER_BIAS_ORDER_NONE] * num_outs
        out_bias_names: list[str | None] = [None] * num_outs
        out_bias_arrs: list[np.ndarray | None] = [None] * num_outs

        # Pattern 1: Dynamic per-token absmax unit-norm + per-output alpha
        matched_dyn_norm = False
        u_name = npu_nd.input[0]
        div_prod = prod_map.get(u_name)
        if (
            div_prod is not None
            and div_prod[1].op_type == "Div"
            and len(div_prod[1].input) == 2
            and div_prod[0] not in removed_node_indices
            and _single_consumer(u_name, npu_idx)
        ):
            div_idx, div_nd = div_prod
            x_f32_cand, alpha_cand = div_nd.input[0], div_nd.input[1]
            add_prod = prod_map.get(alpha_cand)
            if (
                add_prod is not None
                and add_prod[1].op_type == "Add"
                and len(add_prod[1].input) == 2
                and add_prod[0] not in removed_node_indices
                and alpha_cand not in graph_out_names
            ):
                add_idx, add_nd = add_prod
                eps_val: float | None = None
                rmax_cand: str | None = None
                eps_name: str | None = None
                for i_a, i_b in ((0, 1), (1, 0)):
                    ev = _const_scalar_f32(add_nd.input[i_b], init_map, const_node_map, base_dir)
                    if ev is not None and ev > 0.0:
                        eps_val = ev
                        rmax_cand = add_nd.input[i_a]
                        eps_name = add_nd.input[i_b]
                        break
                rmax_prod = prod_map.get(rmax_cand) if rmax_cand else None
                if (
                    eps_val is not None
                    and rmax_cand is not None
                    and eps_name is not None
                    and rmax_prod is not None
                    and rmax_prod[0] not in removed_node_indices
                    and _single_consumer(rmax_cand, add_idx)
                    and _is_reduce_max_last_axis(rmax_prod[1], init_map, const_node_map, base_dir)
                ):
                    rmax_idx, rmax_nd = rmax_prod
                    abs_cand = rmax_nd.input[0]
                    abs_prod = prod_map.get(abs_cand)
                    if (
                        abs_prod is not None
                        and abs_prod[1].op_type == "Abs"
                        and len(abs_prod[1].input) == 1
                        and abs_prod[1].input[0] == x_f32_cand
                        and abs_prod[0] not in removed_node_indices
                        and _single_consumer(abs_cand, rmax_idx)
                    ):
                        abs_idx, _abs_nd = abs_prod
                        out_mul_nodes: list[tuple[int, onnx.NodeProto]] = []
                        all_outs_ok = True
                        for yu_j in npu_nd.output:
                            if yu_j in graph_out_names:
                                all_outs_ok = False
                                break
                            cs = cons_map.get(yu_j, ())
                            if len(cs) != 1:
                                all_outs_ok = False
                                break
                            m_idx, m_nd = cs[0]
                            if (
                                m_idx in removed_node_indices
                                or m_nd.op_type != "Mul"
                                or len(m_nd.input) != 2
                                or not m_nd.output
                                or set(m_nd.input) != {yu_j, alpha_cand}
                            ):
                                all_outs_ok = False
                                break
                            out_mul_nodes.append((m_idx, m_nd))
                        alpha_cons = cons_map.get(alpha_cand, ())
                        expected_alpha_cons = {div_idx, *(m_idx for m_idx, _ in out_mul_nodes)}
                        if (
                            all_outs_ok
                            and len(alpha_cons) == len(expected_alpha_cons)
                            and {c_idx for c_idx, _ in alpha_cons} == expected_alpha_cons
                        ):
                            matched_dyn_norm = True
                            in_norm_mode = WRAPPER_NORM_PER_TOKEN_ABSMAX
                            in_norm_eps = eps_val
                            out_denorm_mode = WRAPPER_DENORM_PER_TOKEN_ALPHA
                            local_removed.extend([abs_idx, rmax_idx, add_idx, div_idx])
                            local_consts.append(eps_name)
                            if len(rmax_nd.input) == 2:
                                local_consts.append(rmax_nd.input[1])

                            new_in_name = x_f32_cand
                            cast_prod = prod_map.get(x_f32_cand)
                            if (
                                cast_prod is not None
                                and cast_prod[1].op_type == "Cast"
                                and len(cast_prod[1].input) == 1
                                and cast_prod[0] not in removed_node_indices
                                and x_f32_cand not in graph_out_names
                                and _node_int_attr(cast_prod[1], "to", 0) == int(TensorProto.FLOAT)
                            ):
                                x_src = cast_prod[1].input[0]
                                x_f32_cons = cons_map.get(x_f32_cand, ())
                                if (
                                    elem_types.get(x_src) in WRAPPER_SUPPORTED_CAST_DTYPES
                                    and len(x_f32_cons) == 2
                                    and {c_idx for c_idx, _ in x_f32_cons} == {abs_idx, div_idx}
                                ):
                                    in_cast = int(elem_types[x_src])
                                    new_in_name = x_src
                                    local_removed.append(cast_prod[0])

                            for j, (m_idx, m_nd) in enumerate(out_mul_nodes):
                                local_removed.append(m_idx)
                                fin_t, oc, bo, bn, ba = _match_output_post_ops(
                                    m_nd.output[0], local_removed, local_consts
                                )
                                new_out_names[j] = fin_t
                                out_casts[j] = oc
                                out_bias_orders[j] = bo
                                out_bias_names[j] = bn
                                out_bias_arrs[j] = ba

        # Pattern 2: Static scalar / cast / bias wrappers
        if not matched_dyn_norm:
            cur_in = npu_nd.input[0]
            downstream_idx = npu_idx

            p_add = prod_map.get(cur_in)
            if (
                p_add is not None
                and p_add[1].op_type == "Add"
                and len(p_add[1].input) == 2
                and p_add[0] not in removed_node_indices
                and _single_consumer(cur_in, downstream_idx)
            ):
                for i_x, i_b in ((0, 1), (1, 0)):
                    b_res = _const_bias_1d(
                        p_add[1].input[i_b],
                        init_map,
                        const_node_map,
                        base_dir,
                        allowed_dtypes=(int(TensorProto.FLOAT),),
                    )
                    if b_res is not None and p_add[1].input[i_x] not in init_map:
                        in_bias_arr = b_res[0]
                        in_bias_name = p_add[1].input[i_b]
                        local_removed.append(p_add[0])
                        local_consts.append(in_bias_name)
                        cur_in = p_add[1].input[i_x]
                        downstream_idx = p_add[0]
                        break

            p_mul = prod_map.get(cur_in)
            if (
                p_mul is not None
                and p_mul[1].op_type == "Mul"
                and len(p_mul[1].input) == 2
                and p_mul[0] not in removed_node_indices
                and _single_consumer(cur_in, downstream_idx)
            ):
                for i_x, i_s in ((0, 1), (1, 0)):
                    sv = _const_scalar_f32(p_mul[1].input[i_s], init_map, const_node_map, base_dir)
                    if sv is not None and p_mul[1].input[i_x] not in init_map:
                        in_scale = sv
                        local_removed.append(p_mul[0])
                        local_consts.append(p_mul[1].input[i_s])
                        cur_in = p_mul[1].input[i_x]
                        downstream_idx = p_mul[0]
                        break

            p_cast = prod_map.get(cur_in)
            if (
                p_cast is not None
                and p_cast[1].op_type == "Cast"
                and len(p_cast[1].input) == 1
                and p_cast[0] not in removed_node_indices
                and _single_consumer(cur_in, downstream_idx)
                and _node_int_attr(p_cast[1], "to", 0) == int(TensorProto.FLOAT)
            ):
                x_src = p_cast[1].input[0]
                if elem_types.get(x_src) in WRAPPER_SUPPORTED_CAST_DTYPES:
                    in_cast = int(elem_types[x_src])
                    local_removed.append(p_cast[0])
                    cur_in = x_src

            new_in_name = cur_in

            for j, yu_j in enumerate(npu_nd.output):
                cur_out = yu_j
                if cur_out not in graph_out_names:
                    cs = cons_map.get(cur_out, ())
                    if len(cs) == 1:
                        m_idx, m_nd = cs[0]
                        if (
                            m_idx not in removed_node_indices
                            and m_idx not in local_removed
                            and m_nd.op_type == "Mul"
                            and len(m_nd.input) == 2
                            and m_nd.output
                        ):
                            other = m_nd.input[1] if m_nd.input[0] == cur_out else m_nd.input[0]
                            sv = _const_scalar_f32(other, init_map, const_node_map, base_dir)
                            if sv is not None:
                                out_scales[j] = sv
                                local_removed.append(m_idx)
                                local_consts.append(other)
                                cur_out = m_nd.output[0]

                fin_t, oc, bo, bn, ba = _match_output_post_ops(cur_out, local_removed, local_consts)
                new_out_names[j] = fin_t
                out_casts[j] = oc
                out_bias_orders[j] = bo
                out_bias_names[j] = bn
                out_bias_arrs[j] = ba

        if not local_removed:
            continue

        old_outs = list(npu_nd.output)
        npu_nd.input[0] = new_in_name
        for j, fin_t in enumerate(new_out_names):
            npu_nd.output[j] = fin_t
            if fin_t != old_outs[j] and fin_t not in graph_out_names:
                out_dt = out_casts[j] if out_casts[j] != WRAPPER_CAST_NONE else int(TensorProto.FLOAT)
                fused_output_vi_updates[fin_t] = (old_outs[j], out_dt)

        w_attrs: list[onnx.AttributeProto] = [
            helper.make_attribute("wrapper_fusion_version", int(WRAPPER_FUSION_VERSION)),
            helper.make_attribute("wrapper_in_cast", int(in_cast)),
        ]
        if in_norm_mode != WRAPPER_NORM_NONE:
            assert in_norm_eps is not None
            w_attrs.append(helper.make_attribute("wrapper_in_norm_mode", int(in_norm_mode)))
            w_attrs.append(helper.make_attribute("wrapper_in_norm_eps", float(in_norm_eps)))
            w_attrs.append(helper.make_attribute("wrapper_out_denorm_mode", int(out_denorm_mode)))
        if in_scale is not None:
            w_attrs.append(helper.make_attribute("wrapper_in_scale", float(in_scale)))
        if in_bias_name is not None and in_bias_arr is not None:
            w_attrs.append(helper.make_attribute("wrapper_in_bias_init", str(in_bias_name)))
            w_attrs.append(
                helper.make_attribute(
                    "wrapper_in_bias_tensor",
                    numpy_helper.from_array(in_bias_arr, name=str(in_bias_name)),
                )
            )

        if any(s is not None for s in out_scales):
            eff_scales = [1.0 if s is None else float(s) for s in out_scales]
            if len(eff_scales) == 1 or all(s == eff_scales[0] for s in eff_scales):
                w_attrs.append(helper.make_attribute("wrapper_out_scale", float(eff_scales[0])))
            w_attrs.append(helper.make_attribute("wrapper_out_scales", eff_scales))

        uniform_out_cast = out_casts[0] if all(c == out_casts[0] for c in out_casts) else WRAPPER_CAST_MIXED
        w_attrs.append(helper.make_attribute("wrapper_out_cast", int(uniform_out_cast)))
        if any(c != WRAPPER_CAST_NONE for c in out_casts):
            w_attrs.append(helper.make_attribute("wrapper_out_casts", [int(c) for c in out_casts]))

        if any(o != WRAPPER_BIAS_ORDER_NONE for o in out_bias_orders):
            w_attrs.append(helper.make_attribute("wrapper_out_bias_order", [int(o) for o in out_bias_orders]))
            if out_bias_orders[0] != WRAPPER_BIAS_ORDER_NONE and out_bias_names[0] is not None:
                w_attrs.append(helper.make_attribute("wrapper_out_bias_init", str(out_bias_names[0])))
            for j in range(num_outs):
                if out_bias_orders[j] != WRAPPER_BIAS_ORDER_NONE:
                    assert out_bias_names[j] is not None and out_bias_arrs[j] is not None
                    w_attrs.append(
                        helper.make_attribute(f"wrapper_out_bias_{j}_init", str(out_bias_names[j]))
                    )
                    w_attrs.append(
                        helper.make_attribute(
                            f"wrapper_out_bias_{j}_tensor",
                            numpy_helper.from_array(out_bias_arrs[j], name=str(out_bias_names[j])),
                        )
                    )

        npu_nd.attribute.extend(w_attrs)
        removed_node_indices.update(local_removed)
        removed_const_inputs.update(local_consts)

        stats["fused_islands"] += 1
        stats["removed_nodes"] += len(local_removed)
        if in_cast != WRAPPER_CAST_NONE:
            stats["fused_in_casts"] += 1
        if in_norm_mode != WRAPPER_NORM_NONE:
            stats["fused_in_norms"] += 1
            stats["fused_out_denorms"] += num_outs
        if in_scale is not None:
            stats["fused_in_scales"] += 1
        if in_bias_name is not None:
            stats["fused_in_biases"] += 1
        stats["fused_out_scales"] += sum(1 for s in out_scales if s is not None)
        stats["fused_out_biases"] += sum(1 for o in out_bias_orders if o != WRAPPER_BIAS_ORDER_NONE)
        stats["fused_out_casts"] += sum(1 for c in out_casts if c != WRAPPER_CAST_NONE)

    if not removed_node_indices:
        return stats

    kept_nodes = [nd for idx, nd in enumerate(graph.node) if idx not in removed_node_indices]
    used_after = set(graph_out_names)
    for nd in kept_nodes:
        for inp in nd.input:
            if inp:
                used_after.add(inp)
    final_nodes: list[onnx.NodeProto] = []
    for nd in kept_nodes:
        if (
            nd.op_type == "Constant"
            and nd.output
            and all(o in removed_const_inputs and o not in used_after for o in nd.output if o)
        ):
            stats["removed_nodes"] += 1
            continue
        final_nodes.append(nd)
    graph.ClearField("node")
    graph.node.extend(final_nodes)

    used_inits_after = set(graph_out_names)
    for nd in graph.node:
        for inp in nd.input:
            if inp:
                used_inits_after.add(inp)
    kept_inits = [
        t
        for t in graph.initializer
        if (t.name not in removed_const_inputs) or (t.name in used_inits_after)
    ]
    graph.ClearField("initializer")
    graph.initializer.extend(kept_inits)

    old_vi_map = {vi.name: vi for vi in graph.value_info if vi.name}
    live_outputs = {o for nd in graph.node for o in nd.output if o}
    new_vis: list[onnx.ValueInfoProto] = []
    seen_vis: set[str] = set()
    for vi in graph.value_info:
        if vi.name in live_outputs and vi.name not in graph_out_names and vi.name not in seen_vis:
            new_vis.append(vi)
            seen_vis.add(vi.name)
    for fin_t, (old_yu, out_dt) in fused_output_vi_updates.items():
        if fin_t in seen_vis or fin_t in graph_out_names or fin_t not in live_outputs:
            continue
        src_vi = old_vi_map.get(old_yu)
        if src_vi is not None and src_vi.type.HasField("tensor_type"):
            dims_list: list[str | int] = []
            for d in src_vi.type.tensor_type.shape.dim:
                if d.dim_param:
                    dims_list.append(d.dim_param)
                elif d.dim_value > 0:
                    dims_list.append(int(d.dim_value))
                else:
                    dims_list.append(0)
            new_vis.append(helper.make_tensor_value_info(fin_t, out_dt, dims_list))
            seen_vis.add(fin_t)
    graph.ClearField("value_info")
    graph.value_info.extend(new_vis)

    return stats


def build_g04_llm_attrs_contract() -> dict[str, Any]:
    """Return the frozen G-04 Multi-M Tier & Wrapper Fusion CustomOp/Manifest contract."""
    return {
        "schema_version": G04_ATTRS_CONTRACT_VERSION,
        "contract_id": "G-04",
        "contract_name": "litenpu_llm_mtier_and_wrapper_fusion_attrs_contract",
        "status": "FROZEN",
        "applies_to_op": {
            "domain": LITENPU_CUSTOM_OP_DOMAIN,
            "op_type": LITENPU_CUSTOM_OP_NAME,
        },
        "producers": [
            "software/llm/common/quant_compile.py",
            "software/llm/export/onnx_exporter.py",
            "software/llm/export/hf_exporter.py",
        ],
        "consumers": [
            "adapters/onnxruntime/litenpu_ort_custom_op.c",
            "adapters/onnxruntime/ep_context.py",
            "spec/ep_context.json",
        ],
        "compatibility_policy": {
            "default_mode_byte_identical": True,
            "legacy_attrs_preserved": [
                "fallback_policy",
                "litenpu_pkg_path",
                "litenpu_pkg_prefill_path",
                "strip_batch_enable",
                "batch_split_max_chunk",
                "num_shards",
                "parallel_mode",
                "shard_in_offsets",
                "shard_in_indices",
                "shard_out_offsets",
                "shard_out_map",
                "shard_{s}_pkg_path",
                "shard_{s}_prefill_path",
            ],
            "legacy_manifest_fields_preserved": [
                "schema_version",
                "prefill_m",
                "lm_head_dtype",
                "islands[*].m1_pkg",
                "islands[*].prefill_pkg",
                "islands[*].shards[*].m1_pkg",
                "islands[*].shards[*].prefill_pkg",
                "layers[*].islands_m1",
                "lm_head_island.m1_pkg",
                "lm_head_island.prefill_pkg",
            ],
            "relative_paths_only": True,
            "zero_public_runtime_llm_fields": True,
            "frozen_cpu_fallback_untouched": True,
            "spec_ops_json_untouched": True,
            "deferred_scope": [
                "A4.2_FFN_SwiGLU_full_fusion",
                "L2.7_A3.3_package_family_disk_dedup",
            ],
        },
        "multi_m_tier_contract": {
            "wp": "A3.1+L2.5a / A3.2+L2.5b",
            "cli_flag": "--prefill-m-tiers",
            "cli_default": None,
            "override_flag": "--allow-more-tiers",
            "default_max_total_tiers": DEFAULT_MAX_M_TIERS,
            "hard_max_total_tiers": HARD_MAX_M_TIERS,
            "default_preset_example": [1, 8, 16, 32],
            "shared_weight_bo_contract": {
                "runtime_api": "litenpu_model_load_buffer_shared",
                "shared_v6_slots": [1, 2],
                "shared_v6_slot_names": ["WEIGHTS", "EPILOGUE"],
                "extra_weight_bo_allowed": 0,
                "vram_multiplier": 1,
                "host_rss_rule": (
                    "A3.2+L2.5b MUST load tier .pkg.bin files via read-only mmap with "
                    "copy_pkg_blob=false, refcounted mmap lifetime spanning donor+borrowers, "
                    "and lazy on-demand tier loading."
                ),
            },
            "legacy_compatibility": {
                "decode_attr": "litenpu_pkg_path (1-shard) / shard_{s}_pkg_path (N-shard) -> M=1",
                "prefill_attr": "litenpu_pkg_prefill_path (1-shard) / shard_{s}_prefill_path (N-shard) -> max(prefill_m_tiers)",
                "manifest_prefill_m": "max(prefill_m_tiers)",
            },
            "custom_op_attributes": [
                {
                    "name": "prefill_m_tiers",
                    "onnx_type": "INTS",
                    "ort_c_getter": "KernelInfoGetAttributeArray_int64",
                    "scope": "single_shard_and_multi_shard",
                    "presence": "optional_only_when_mtier_active",
                    "semantics": "Strictly ascending unique positive prefill M values >= 2 (e.g. [8, 16, 32]).",
                },
                {
                    "name": "litenpu_pkg_tier_paths",
                    "onnx_type": "STRINGS",
                    "ort_c_getter": None,
                    "ort_c_note": (
                        "Canonical ONNX/Python/EPContext relative path list matching prefill_m_tiers; "
                        "ORT C API v17-v21 lacks KernelInfoGetAttributeArray_string so C adapters read "
                        "litenpu_pkg_tier_{t}_path."
                    ),
                    "scope": "single_shard",
                    "presence": "optional_only_when_mtier_active",
                    "semantics": "Relative .pkg.bin filenames matching prefill_m_tiers (zero absolute paths).",
                },
                {
                    "name": "litenpu_pkg_tier_{t}_path",
                    "onnx_type": "STRING",
                    "ort_c_getter": "KernelInfoGetAttribute_string",
                    "scope": "single_shard",
                    "presence": "optional_only_when_mtier_active",
                    "semantics": "Indexed companion relative .pkg.bin filename for tier t in 0..len(prefill_m_tiers)-1.",
                },
                {
                    "name": "shard_{s}_tier_paths",
                    "onnx_type": "STRINGS",
                    "ort_c_getter": None,
                    "scope": "multi_shard",
                    "presence": "optional_only_when_mtier_active",
                    "semantics": "Canonical relative .pkg.bin path list for shard s matching prefill_m_tiers.",
                },
                {
                    "name": "shard_{s}_tier_{t}_path",
                    "onnx_type": "STRING",
                    "ort_c_getter": "KernelInfoGetAttribute_string",
                    "scope": "multi_shard",
                    "presence": "optional_only_when_mtier_active",
                    "semantics": "Indexed companion relative .pkg.bin filename for shard s, tier t.",
                },
            ],
            "manifest_fields": {
                "top_level": ["prefill_m_tiers"],
                "rewrite_single_shard_island": ["tier_pkg_paths"],
                "sharded_island_shard_entry": ["tier_pkg_paths"],
                "export_layer_unsharded": ["islands_tiers"],
                "export_lm_head_unsharded": ["tier_pkg_paths"],
            },
            "rejection_boundaries": [
                "Empty prefill_m_tiers or any entry <= 0",
                "Unsorted or duplicate prefill_m_tiers entries",
                "No prefill tier M >= 2 (use --prefill-m 1 for decode-only)",
                "Total tiers (1 + len(prefill_m_tiers)) > 4 without --allow-more-tiers",
                "Total tiers (1 + len(prefill_m_tiers)) > 8 even with --allow-more-tiers",
                "Mismatch between len(tier_paths) and len(prefill_m_tiers)",
                "Absolute path, drive prefix, backslash, or '..' traversal in any tier path",
                "In A3.2+L2.5b: cross-device donor, uninitialized/destroyed donor, or non-identical WEIGHTS/EPILOGUE bytes must never borrow donor BO",
            ],
        },
        "wrapper_fusion_contract": {
            "wp": "A4.1a / A4.1b",
            "cli_flag": "--enable-wrapper-fusion",
            "cli_default": False,
            "version": WRAPPER_FUSION_VERSION,
            "bit_exact_requirement": "0-ULP FP32 evaluation order across FP32/FP16/multi-output/bias boundaries",
            "supported_cast_dtypes": {
                "FLOAT16": int(onnx.TensorProto.FLOAT16),
            },
            "enum_codes": {
                "wrapper_in_norm_mode": {
                    "NONE": WRAPPER_NORM_NONE,
                    "PER_TOKEN_ABSMAX_UNIT": WRAPPER_NORM_PER_TOKEN_ABSMAX,
                },
                "wrapper_out_denorm_mode": {
                    "NONE": WRAPPER_DENORM_NONE,
                    "PER_TOKEN_ALPHA_MUL": WRAPPER_DENORM_PER_TOKEN_ALPHA,
                },
                "wrapper_cast": {
                    "MIXED": WRAPPER_CAST_MIXED,
                    "NONE": WRAPPER_CAST_NONE,
                    "FLOAT16": int(onnx.TensorProto.FLOAT16),
                },
                "wrapper_out_bias_order": {
                    "NONE": WRAPPER_BIAS_ORDER_NONE,
                    "BEFORE_CAST_F32": WRAPPER_BIAS_ORDER_BEFORE_CAST,
                    "AFTER_CAST_NATIVE": WRAPPER_BIAS_ORDER_AFTER_CAST,
                },
            },
            "custom_op_attributes": [
                {
                    "name": "wrapper_fusion_version",
                    "onnx_type": "INT",
                    "ort_c_getter": "KernelInfoGetAttribute_int64",
                    "presence": "required_when_fused",
                    "semantics": "Contract version (1). Absent when wrapper fusion is disabled or 0 ops fused on node.",
                },
                {
                    "name": "wrapper_in_cast",
                    "onnx_type": "INT",
                    "ort_c_getter": "KernelInfoGetAttribute_int64",
                    "presence": "required_when_fused",
                    "semantics": "Input source TensorProto dtype cast to FP32 before norm/scale: 0=none, 10=FLOAT16.",
                },
                {
                    "name": "wrapper_in_norm_mode",
                    "onnx_type": "INT",
                    "ort_c_getter": "KernelInfoGetAttribute_int64",
                    "presence": "optional_when_dynamic_norm_fused",
                    "semantics": "0=none/static (default if absent), 1=PER_TOKEN_ABSMAX_UNIT.",
                },
                {
                    "name": "wrapper_in_norm_eps",
                    "onnx_type": "FLOAT",
                    "ort_c_getter": "KernelInfoGetAttribute_float",
                    "presence": "required_when_in_norm_mode_1",
                    "semantics": "Positive finite FP32 epsilon added to row absmax before division (e.g. 1e-6).",
                },
                {
                    "name": "wrapper_in_scale",
                    "onnx_type": "FLOAT",
                    "ort_c_getter": "KernelInfoGetAttribute_float",
                    "presence": "optional_when_static_in_scale_fused",
                    "semantics": "Finite FP32 scalar multiplier applied to input after wrapper_in_cast.",
                },
                {
                    "name": "wrapper_in_bias_init",
                    "onnx_type": "STRING",
                    "ort_c_getter": "KernelInfoGetAttribute_string",
                    "presence": "optional_when_static_in_bias_fused",
                    "semantics": "Metadata name of fused input bias initializer (paired with wrapper_in_bias_tensor).",
                },
                {
                    "name": "wrapper_in_bias_tensor",
                    "onnx_type": "TENSOR",
                    "ort_c_getter": "KernelInfoGetAttribute_tensor",
                    "presence": "required_when_in_bias_init_present",
                    "semantics": "Contiguous 1D/scalar FLOAT bias tensor payload.",
                },
                {
                    "name": "wrapper_out_denorm_mode",
                    "onnx_type": "INT",
                    "ort_c_getter": "KernelInfoGetAttribute_int64",
                    "presence": "required_when_in_norm_mode_1",
                    "semantics": "0=none/static (default if absent), 1=PER_TOKEN_ALPHA_MUL (multiply every output by row alpha in FP32).",
                },
                {
                    "name": "wrapper_out_scale",
                    "onnx_type": "FLOAT",
                    "ort_c_getter": "KernelInfoGetAttribute_float",
                    "presence": "optional_when_uniform_static_out_scale_fused",
                    "semantics": "Finite FP32 scalar output multiplier when single-output or uniform across outputs.",
                },
                {
                    "name": "wrapper_out_scales",
                    "onnx_type": "FLOATS",
                    "ort_c_getter": "KernelInfoGetAttributeArray_float",
                    "presence": "optional_when_any_static_out_scale_fused",
                    "semantics": "Per-output finite FP32 scalar multipliers (length == num_outputs; 1.0 if none).",
                },
                {
                    "name": "wrapper_out_cast",
                    "onnx_type": "INT",
                    "ort_c_getter": "KernelInfoGetAttribute_int64",
                    "presence": "required_when_fused",
                    "semantics": "Uniform output cast target dtype (0=none, 10=FLOAT16) or -1=MIXED (read wrapper_out_casts).",
                },
                {
                    "name": "wrapper_out_casts",
                    "onnx_type": "INTS",
                    "ort_c_getter": "KernelInfoGetAttributeArray_int64",
                    "presence": "optional_when_any_out_cast_fused",
                    "semantics": "Per-output target cast dtype array (length == num_outputs; each in {0, 10}).",
                },
                {
                    "name": "wrapper_out_bias_order",
                    "onnx_type": "INTS",
                    "ort_c_getter": "KernelInfoGetAttributeArray_int64",
                    "presence": "optional_when_any_out_bias_fused",
                    "semantics": "Per-output bias order (length == num_outputs): 0=none, 1=add FP32 before cast, 2=cast then add native bias.",
                },
                {
                    "name": "wrapper_out_bias_init",
                    "onnx_type": "STRING",
                    "ort_c_getter": "KernelInfoGetAttribute_string",
                    "presence": "optional_when_output_0_bias_fused",
                    "semantics": "Alias metadata name for output 0 fused bias initializer (equals wrapper_out_bias_0_init).",
                },
                {
                    "name": "wrapper_out_bias_{j}_init",
                    "onnx_type": "STRING",
                    "ort_c_getter": "KernelInfoGetAttribute_string",
                    "presence": "required_for_each_j_with_bias_order_nonzero",
                    "semantics": "Metadata name of fused bias initializer for output index j.",
                },
                {
                    "name": "wrapper_out_bias_{j}_tensor",
                    "onnx_type": "TENSOR",
                    "ort_c_getter": "KernelInfoGetAttribute_tensor",
                    "presence": "required_for_each_j_with_bias_order_nonzero",
                    "semantics": "Contiguous 1D/scalar FLOAT (order=1) or FLOAT16 (order=2) bias tensor payload for output j.",
                },
            ],
            "manifest_fields": {
                "top_level": [
                    "wrapper_fusion_enabled",
                    "wrapper_fusion_version",
                    "wrapper_fusion_stats",
                ],
            },
            "non_eligible_ops_never_fused": [
                "Sigmoid",
                "Silu",
                "SwiGLU",
                "Softmax",
                "RMSNorm",
                "LayerNormalization",
                "SkipSimplifiedLayerNormalization",
                "MatMul",
                "MatMulNBits",
                "Gemm",
                "Conv",
                "dynamic_Mul",
                "non_scalar_Mul",
                "dynamic_residual_Add",
                "Cast_BFLOAT16",
                "Cast_INT",
            ],
            "rejection_boundaries": [
                "wrapper_fusion_version != 1",
                "wrapper_in_cast not in {0, 10}",
                "wrapper_out_cast not in {-1, 0, 10}, or wrapper_out_casts length != num_outputs or element not in {0, 10}",
                "wrapper_in_norm_mode not in {0, 1} or wrapper_out_denorm_mode != wrapper_in_norm_mode",
                "wrapper_in_norm_mode == 1 with missing, non-finite, or <= 0 wrapper_in_norm_eps",
                "Non-finite wrapper_in_scale or wrapper_out_scales[j], or len(wrapper_out_scales) != num_outputs",
                "len(wrapper_out_bias_order) != num_outputs or element not in {0, 1, 2}",
                "wrapper_out_bias_order[j] == 2 when output j cast is 0 (no cast)",
                "wrapper_out_bias_order[j] != 0 with missing/wrong-dtype/wrong-length wrapper_out_bias_{j}_tensor",
            ],
        },
    }


# --------------------------------------------------------------------------- #
# Bundle 0-ULP Hardware Parity Verification                                   #
# --------------------------------------------------------------------------- #


def _select_manifest_island_records(
    manifest: dict[str, Any],
    *,
    max_layers_check: int,
    include_lm_head: bool = True,
) -> list[dict[str, Any]]:
    """Select decoder islands up to `max_layers_check` plus the `lm_head` island."""
    islands = manifest.get("islands")
    if not isinstance(islands, list):
        return []
    records = [rec for rec in islands if isinstance(rec, dict)]
    n_decoder = max(1, int(max_layers_check)) * 4
    selected = list(records[:n_decoder])
    if not include_lm_head:
        return selected

    lm_head_rec: dict[str, Any] | None = None
    for rec in records:
        if str(rec.get("name", "")) == "lm_head":
            lm_head_rec = rec
            break
    if lm_head_rec is None:
        for rec in records:
            outputs = rec.get("outputs")
            if not isinstance(outputs, list):
                continue
            if any(
                isinstance(out, dict) and str(out.get("orig_output", "")) == "logits"
                for out in outputs
            ):
                lm_head_rec = rec
                break
    if lm_head_rec is not None and all(rec is not lm_head_rec for rec in selected):
        selected.append(lm_head_rec)
    return selected


def verify_bundle_hw_parity(
    bundle_dir: Path,
    plugin_so: Path,
    hw_dir: Path | None,
    uri: str,
    max_layers_check: int = 2,
    seq_lens: tuple[int, ...] = (1, 35),
    include_lm_head: bool = True,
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

    probe_islands: list[
        tuple[str, str, str, list[dict[str, Any]] | None, int, list[tuple[str, int, float]]]
    ] = []

    def _append_island_record(rec: dict[str, Any]) -> None:
        shards_rec = rec.get("shards") if int(rec.get("num_shards", 1)) >= 2 else None
        probe_islands.append(
            (
                str(rec["name"]),
                str(rec.get("m1_pkg", "")),
                str(rec.get("prefill_pkg", "")),
                shards_rec,
                int(rec["in_dim"]),
                [(str(o["name"]), int(o["out_dim"]), float(o["out_scale"])) for o in rec["outputs"]],
            )
        )

    if "islands" in manifest:
        n_layers = min(int(manifest["llm_config"]["num_hidden_layers"]), int(max_layers_check))
        for rec in _select_manifest_island_records(
            manifest,
            max_layers_check=max_layers_check,
            include_lm_head=include_lm_head,
        ):
            _append_island_record(rec)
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
        lm_head_rec = manifest.get("lm_head_island")
        if include_lm_head and isinstance(lm_head_rec, dict):
            _append_island_record(lm_head_rec)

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
                shard_files = [
                    (str(s_info["m1_pkg"]), str(s_info.get("prefill_pkg") or ""))
                    for s_info in shards_rec
                ]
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
                [
                    helper.make_node(
                        LITENPU_CUSTOM_OP_NAME,
                        ["u"],
                        out_names,
                        domain=LITENPU_CUSTOM_OP_DOMAIN,
                        **attrs,
                    )
                ],
                f"parity_{label}",
                [helper.make_tensor_value_info("u", TensorProto.FLOAT, ["B", "S", in_d])],
                [
                    helper.make_tensor_value_info(n, TensorProto.FLOAT, ["B", "S", od])
                    for n, od, _ in outs_meta
                ],
            )
            probe_m = helper.make_model(
                probe_g,
                opset_imports=[
                    helper.make_opsetid("", 17),
                    helper.make_opsetid(LITENPU_CUSTOM_OP_DOMAIN, 1),
                ],
                ir_version=8,
            )
            so = ort.SessionOptions()
            so.register_custom_ops_library(str(plugin_so))
            sess = ort.InferenceSession(
                probe_m.SerializeToString(), sess_options=so, providers=["CPUExecutionProvider"]
            )
            huge_output = max((int(od) for _, od, _ in outs_meta), default=0) > 32768

            if shards_rec is not None and len(shards_rec) >= 2:
                shard_emus = [
                    GoldenTileEmulator(str(pkgs_dir / str(s_info["m1_pkg"])), hw_config=hw_cfg)
                    for s_info in shards_rec
                ]
                for seq_len in seq_lens:
                    uq_all = rng.integers(-127, 128, size=(1, seq_len, in_d), dtype=np.int8)
                    u = uq_all.astype(np.float32) * np.float32(unit_in_scale)
                    got_list = sess.run(None, {"u": u})
                    row_indices = sorted({0, seq_len - 1}) if huge_output else list(range(seq_len))
                    for r in row_indices:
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
                    uq_all = rng.integers(-127, 128, size=(1, seq_len, in_d), dtype=np.int8)
                    u = uq_all.astype(np.float32) * np.float32(unit_in_scale)
                    got_list = sess.run(None, {"u": u})
                    row_indices = sorted({0, seq_len - 1}) if huge_output else list(range(seq_len))
                    for r in row_indices:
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


__all__ = [
    "CALIBRATION_PROMPTS",
    "DEFAULT_HF_ENDPOINT",
    "DEFAULT_MAX_M_TIERS",
    "G04_ATTRS_CONTRACT_VERSION",
    "HARD_MAX_M_TIERS",
    "SUPPORTED_W4_CALIB_MODES",
    "SUPPORTED_W4_SCHEMES",
    "UNIT_INPUT_SCALE",
    "W4ProjectionSpec",
    "WRAPPER_BIAS_ORDER_AFTER_CAST",
    "WRAPPER_BIAS_ORDER_BEFORE_CAST",
    "WRAPPER_BIAS_ORDER_NONE",
    "WRAPPER_CAST_MIXED",
    "WRAPPER_CAST_NONE",
    "WRAPPER_DENORM_NONE",
    "WRAPPER_DENORM_PER_TOKEN_ALPHA",
    "WRAPPER_FUSION_VERSION",
    "WRAPPER_NORM_NONE",
    "WRAPPER_NORM_PER_TOKEN_ABSMAX",
    "WRAPPER_SUPPORTED_CAST_DTYPES",
    "_select_manifest_island_records",
    "_w4_island_limits",
    "_w4_island_min_shards",
    "assert_pure_hw_package",
    "build_g04_llm_attrs_contract",
    "build_llm_island_subgraph_attrs",
    "build_prepacked_w4_island_onnx",
    "compile_island_worker",
    "compile_planned_w4_islands_batch",
    "dequant_w4_group_asym",
    "download_hub_file",
    "evaluate_w4_quant_accuracy",
    "fuse_litenpu_island_wrappers",
    "make_llm_policy_signal_model",
    "pack_ort_u4_zero_points",
    "parse_prefill_m_tiers",
    "plan_llm_w4_island_shards",
    "quantize_w4_group_asym",
    "quantize_w4_group_calibrated",
    "resolve_w4_calib_mode",
    "summarize_w4_accuracy_records",
    "unit_output_scale",
    "validate_relative_pkg_path",
    "validate_w4_block_size",
    "validate_w4_hw_support",
    "verify_bundle_hw_parity",
]
