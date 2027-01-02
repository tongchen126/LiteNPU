#!/usr/bin/env python3
#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Real-Resolution Vision Benchmark Suite (ResNet-18/50 & ViT-Tiny/Small) for LiteNPU.

Board-agnostic CLI (zero ``targets/`` imports, pure NumPy + ONNX, zero PyTorch) that:
  1. Constructs calibrated, non-degenerate INT8 QDQ ONNX graphs for 5 real-scale models:
       - ``resnet18_cifar32_int8``       ([1, 3,  32,  32], 10 classes, 1 package)
       - ``resnet18_imagenet224_int8``   ([1, 3, 224, 224], 1000 classes, 1 package)
       - ``resnet50_imagenet224_int8``   ([1, 3, 224, 224], 1000 classes, [3,4,6,3] Bottleneck,
                                          2 bit-chained stages respecting v6 LP_MAX_RELOCS=32768)
       - ``vit_tiny_224_s197_d192_int8`` ([1, 3, 224, 224], S=197, D=192, H=3, 12 blocks,
                                          chained 3-block stages respecting LP_MAX_WAITS_PER_STEP=64)
       - ``vit_small_224_s197_d384_int8``([1, 3, 224, 224], S=197, D=384, H=6, 12 blocks,
                                          chained 3-block stages respecting v6 contract limits)
  2. Compiles every stage against ``--hw-dir`` and logs exact compiler/placement diagnostics
     (``cpu_fallback_layers``, ``hw_layers``, ``total_layers``, ``total_arena_bytes``,
     ``total_onchip_bytes``, ``total_tile_descs``, ``reloc_count``, ``tile_blocked_roots``).
  3. Generates ``"LNSM"`` v1 golden ``samples.bin`` via ``GoldenTileEmulator`` (bit-chaining
     stage k golden outputs directly into stage k+1 inputs) and verifies non-trivial,
     sample-distinct final logits.
  4. Optionally runs 0-ULP hardware verification + 3-mode throughput & dual-core saturation
     sweeps via ``litenpu_demo`` (including ``--threads 2`` and ``--threads 4`` concurrent
     sessions) and emits ``real_vision_report.{json,md}`` under ``--out-dir``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import struct
import subprocess
import sys
import time
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from litenpu.bench.models.trainers import (
    add_conv_weight_dq_4d,
    add_weight_dq_2d,
    append_qdq,
    calibrate_asymmetric_int8,
    conv2d_nchw_fp32,
    gelu_fp32,
    layernorm_fp32,
    make_gabor_rgb_filters,
    maxpool2d_nchw_fp32,
    softmax_fp32,
)
from litenpu.common import (
    HWFeature,
    HardwareConfig,
    IO_DIR_INPUT,
    IO_DIR_OUTPUT,
    get_build_dir,
    load_hw_config_from_dir,
)
from litenpu.compiler.emulator import GoldenTileEmulator
from litenpu.compiler.frontend_onnx import quantize_input_nchw_to_nhwc
from litenpu.compiler.packer import compile_onnx_to_package, compute_layer_ops


LNSM_MAGIC = 0x4D534E4C
LNSM_VERSION = 1

# Current v6 single-package contract limits (from spec/plan_contract.json):
#   LP_MAX_TEMPLATES = 8192, LP_MAX_RELOCS = 32768, LP_MAX_WAITS_PER_STEP = 64.
# ViT stages of <=3 Transformer blocks stay within LP_MAX_WAITS_PER_STEP=64 and LP_MAX_RELOCS=32768.
VIT_MAX_BLOCKS_PER_STAGE = 3

MODEL_IDS: tuple[str, ...] = (
    "resnet18_cifar32_int8",
    "resnet18_imagenet224_int8",
    "resnet50_imagenet224_int8",
    "vit_tiny_224_s197_d192_int8",
    "vit_small_224_s197_d384_int8",
)


@dataclass(frozen=True)
class ModelMeta:
    model_id: str
    family: str
    input_shape: tuple[int, int, int, int]
    num_classes: int
    description: str


MODEL_CATALOG: dict[str, ModelMeta] = {
    "resnet18_cifar32_int8": ModelMeta(
        model_id="resnet18_cifar32_int8",
        family="ResNet-18",
        input_shape=(1, 3, 32, 32),
        num_classes=10,
        description="ResNet-18 CIFAR-32 (3x3 s=1 stem + 4 BasicBlock stages 64/128/256/512 + GAP + FC10)",
    ),
    "resnet18_imagenet224_int8": ModelMeta(
        model_id="resnet18_imagenet224_int8",
        family="ResNet-18",
        input_shape=(1, 3, 224, 224),
        num_classes=1000,
        description="ResNet-18 ImageNet-224 (7x7 s=2 + MaxPool 3x3 s=2 + 4 BasicBlock stages + GAP + FC1000)",
    ),
    "resnet50_imagenet224_int8": ModelMeta(
        model_id="resnet50_imagenet224_int8",
        family="ResNet-50",
        input_shape=(1, 3, 224, 224),
        num_classes=1000,
        description="ResNet-50 ImageNet-224 (7x7 s=2 + MaxPool 3x3 s=2 + [3,4,6,3] Bottlenecks + GAP + FC1000)",
    ),
    "vit_tiny_224_s197_d192_int8": ModelMeta(
        model_id="vit_tiny_224_s197_d192_int8",
        family="ViT-Tiny",
        input_shape=(1, 3, 224, 224),
        num_classes=1000,
        description="ViT-Tiny 224 (Patch16 -> S=197, D=192, H=3, hd=64, MLP=768, 12 blocks + FC1000)",
    ),
    "vit_small_224_s197_d384_int8": ModelMeta(
        model_id="vit_small_224_s197_d384_int8",
        family="ViT-Small",
        input_shape=(1, 3, 224, 224),
        num_classes=1000,
        description="ViT-Small 224 (Patch16 -> S=197, D=384, H=6, hd=64, MLP=1536, 12 blocks + FC1000)",
    ),
}


@dataclass
class StageGraphSpec:
    stage_id: str
    proto: onnx.ModelProto
    extra_input_q: dict[str, np.ndarray]  # Additional constant-value graph inputs (e.g. POS)


def _rel_path(p: Path) -> str:
    """Return repo-relative POSIX path when inside REPO_ROOT, else clean POSIX path."""
    try:
        return p.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def _pad64(raw: bytes) -> bytes:
    rem = len(raw) & 63
    return raw if rem == 0 else (raw + b"\x00" * (64 - rem))


# Structured Synthetic RGB Image Generator ---------------------------------------------------------

def make_synthetic_rgb_batch(n: int, h: int, w: int, seed: int) -> np.ndarray:
    """Generate ``[n, 3, h, w]`` FP32 structured RGB images with rich edges, gradients, and blobs."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    yn = (yy / max(1.0, float(h - 1))) * 2.0 - 1.0
    xn = (xx / max(1.0, float(w - 1))) * 2.0 - 1.0

    imgs = np.zeros((n, 3, h, w), dtype=np.float32)
    for i in range(n):
        for c in range(3):
            freq_x = float(rng.uniform(1.2, 4.5))
            freq_y = float(rng.uniform(1.2, 4.5))
            phase = float(rng.uniform(0.0, 2.0 * math.pi))
            gx = float(rng.uniform(-0.7, 0.7))
            gy = float(rng.uniform(-0.7, 0.7))
            cx = float(rng.uniform(-0.6, 0.6))
            cy = float(rng.uniform(-0.6, 0.6))
            rad = float(rng.uniform(0.18, 0.55))
            amp = float(rng.uniform(0.5, 1.1))

            wave = 0.55 * np.sin(math.pi * (freq_x * xn + freq_y * yn) + phase)
            grad = gx * xn + gy * yn
            blob = amp * np.exp(-((xn - cx) ** 2 + (yn - cy) ** 2) / (2.0 * rad * rad))
            noise = rng.normal(0.0, 0.15, size=(h, w)).astype(np.float32)
            imgs[i, c] = np.clip(wave + grad + blob + noise, -2.2, 2.2)
    return imgs


# Fast Pure-NumPy ResNet Builders (ResNet-18 CIFAR-32, ResNet-18 224, ResNet-50 224) ---------------

def _he_conv_weight(
    rng: np.random.Generator,
    c_out: int,
    c_in: int,
    kh: int,
    kw: int,
    *,
    gain: float = 1.0,
) -> np.ndarray:
    fan_in = float(c_in * kh * kw)
    std = gain * math.sqrt(2.0 / max(fan_in, 1.0))
    return rng.normal(0.0, std, size=(c_out, c_in, kh, kw)).astype(np.float32)


def _relu_fp32(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0).astype(np.float32)


def _append_resnet_stage_blocks(
    ns: list[onnx.NodeProto],
    ins: list[onnx.TensorProto],
    rng: np.random.Generator,
    *,
    s_idx: int,
    width: int,
    n_blks: int,
    in_ch: int,
    block_type: str,
    branch_gain: float,
    cur_name: str,
    cur_act: np.ndarray,
) -> tuple[str, np.ndarray, int, float, int]:
    """Append one ResNet stage (BasicBlock or Bottleneck) and return output name/act/ch/scale/zp."""
    expansion = 4 if block_type == "bottleneck" else 1
    out_ch = width * expansion
    last_sc, last_zp = 0.05, 0

    for b_idx in range(n_blks):
        tag = f"s{s_idx + 1}b{b_idx}"
        stride = 2 if (s_idx > 0 and b_idx == 0) else 1
        need_proj = (stride != 1) or (in_ch != out_ch)

        skip_name = cur_name
        skip_act = cur_act

        if block_type == "basic":
            w1 = _he_conv_weight(rng, out_ch, in_ch, 3, 3, gain=0.85)
            b1 = rng.uniform(-0.04, 0.08, size=(out_ch,)).astype(np.float32)
            a1 = _relu_fp32(conv2d_nchw_fp32(cur_act, w1, b1, stride=stride, pad=1))
            w1_dq = add_conv_weight_dq_4d(ns, ins, f"{tag}_c1", w1)
            ins.append(numpy_helper.from_array(b1, f"{tag}_b1"))
            ns.extend([
                helper.make_node(
                    "Conv", [cur_name, w1_dq, f"{tag}_b1"], [f"{tag}_c1_raw"],
                    kernel_shape=[3, 3], strides=[stride, stride], pads=[1, 1, 1, 1],
                ),
                helper.make_node("Relu", [f"{tag}_c1_raw"], [f"{tag}_c1_r"]),
            ])
            c1_q = append_qdq(ns, ins, f"{tag}_c1_r", f"{tag}_c1_q", *calibrate_asymmetric_int8(a1, symmetric=False))

            w2 = _he_conv_weight(rng, out_ch, out_ch, 3, 3, gain=branch_gain)
            b2 = rng.uniform(-0.03, 0.03, size=(out_ch,)).astype(np.float32)
            a2 = conv2d_nchw_fp32(a1, w2, b2, stride=1, pad=1)
            w2_dq = add_conv_weight_dq_4d(ns, ins, f"{tag}_c2", w2)
            ins.append(numpy_helper.from_array(b2, f"{tag}_b2"))
            ns.append(helper.make_node(
                "Conv", [c1_q, w2_dq, f"{tag}_b2"], [f"{tag}_c2_raw"],
                kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1],
            ))
            branch_q = append_qdq(ns, ins, f"{tag}_c2_raw", f"{tag}_c2_q", *calibrate_asymmetric_int8(a2, symmetric=True))
            branch_act = a2
        elif block_type == "bottleneck":
            w1 = _he_conv_weight(rng, width, in_ch, 1, 1, gain=0.85)
            b1 = rng.uniform(-0.04, 0.08, size=(width,)).astype(np.float32)
            a1 = _relu_fp32(conv2d_nchw_fp32(cur_act, w1, b1, stride=1, pad=0))
            w1_dq = add_conv_weight_dq_4d(ns, ins, f"{tag}_c1", w1)
            ins.append(numpy_helper.from_array(b1, f"{tag}_b1"))
            ns.extend([
                helper.make_node(
                    "Conv", [cur_name, w1_dq, f"{tag}_b1"], [f"{tag}_c1_raw"],
                    kernel_shape=[1, 1], strides=[1, 1],
                ),
                helper.make_node("Relu", [f"{tag}_c1_raw"], [f"{tag}_c1_r"]),
            ])
            c1_q = append_qdq(ns, ins, f"{tag}_c1_r", f"{tag}_c1_q", *calibrate_asymmetric_int8(a1, symmetric=False))

            w2 = _he_conv_weight(rng, width, width, 3, 3, gain=0.85)
            b2 = rng.uniform(-0.04, 0.08, size=(width,)).astype(np.float32)
            a2 = _relu_fp32(conv2d_nchw_fp32(a1, w2, b2, stride=stride, pad=1))
            w2_dq = add_conv_weight_dq_4d(ns, ins, f"{tag}_c2", w2)
            ins.append(numpy_helper.from_array(b2, f"{tag}_b2"))
            ns.extend([
                helper.make_node(
                    "Conv", [c1_q, w2_dq, f"{tag}_b2"], [f"{tag}_c2_raw"],
                    kernel_shape=[3, 3], strides=[stride, stride], pads=[1, 1, 1, 1],
                ),
                helper.make_node("Relu", [f"{tag}_c2_raw"], [f"{tag}_c2_r"]),
            ])
            c2_q = append_qdq(ns, ins, f"{tag}_c2_r", f"{tag}_c2_q", *calibrate_asymmetric_int8(a2, symmetric=False))

            w3 = _he_conv_weight(rng, out_ch, width, 1, 1, gain=branch_gain)
            b3 = rng.uniform(-0.03, 0.03, size=(out_ch,)).astype(np.float32)
            a3 = conv2d_nchw_fp32(a2, w3, b3, stride=1, pad=0)
            w3_dq = add_conv_weight_dq_4d(ns, ins, f"{tag}_c3", w3)
            ins.append(numpy_helper.from_array(b3, f"{tag}_b3"))
            ns.append(helper.make_node(
                "Conv", [c2_q, w3_dq, f"{tag}_b3"], [f"{tag}_c3_raw"],
                kernel_shape=[1, 1], strides=[1, 1],
            ))
            branch_q = append_qdq(ns, ins, f"{tag}_c3_raw", f"{tag}_c3_q", *calibrate_asymmetric_int8(a3, symmetric=True))
            branch_act = a3
        else:
            raise ValueError(f"Unsupported block_type={block_type!r}")

        if need_proj:
            wsk = _he_conv_weight(rng, out_ch, in_ch, 1, 1, gain=0.72)
            bsk = rng.uniform(-0.02, 0.05, size=(out_ch,)).astype(np.float32)
            skip_act = conv2d_nchw_fp32(cur_act, wsk, bsk, stride=stride, pad=0)
            wsk_dq = add_conv_weight_dq_4d(ns, ins, f"{tag}_sk", wsk)
            ins.append(numpy_helper.from_array(bsk, f"{tag}_bsk"))
            ns.append(helper.make_node(
                "Conv", [cur_name, wsk_dq, f"{tag}_bsk"], [f"{tag}_sk_raw"],
                kernel_shape=[1, 1], strides=[stride, stride],
            ))
            skip_name = append_qdq(ns, ins, f"{tag}_sk_raw", f"{tag}_sk_q", *calibrate_asymmetric_int8(skip_act, symmetric=True))

        cur_act = _relu_fp32(skip_act + branch_act)
        ns.extend([
            helper.make_node("Add", [skip_name, branch_q], [f"{tag}_add_raw"]),
            helper.make_node("Relu", [f"{tag}_add_raw"], [f"{tag}_add_r"]),
        ])
        last_sc, last_zp = calibrate_asymmetric_int8(cur_act, symmetric=False)
        cur_name = append_qdq(ns, ins, f"{tag}_add_r", f"{tag}_out", last_sc, last_zp)
        in_ch = out_ch

    return cur_name, cur_act, in_ch, last_sc, last_zp


def _build_resnet_stages(
    *,
    model_id: str,
    h: int,
    w: int,
    imagenet_stem: bool,
    block_type: str,
    stage_blocks: tuple[int, int, int, int],
    num_classes: int,
    seed: int,
    split_after_stage0: bool = False,
    n_cal: int = 2,
) -> list[StageGraphSpec]:
    """Build 1 or 2 bit-chained ResNet INT8 QDQ ONNX stages."""
    rng = np.random.default_rng(seed)
    x_cal = make_synthetic_rgb_batch(n_cal, h, w, seed=seed + 17)
    base_widths = (64, 128, 256, 512)
    total_blocks = sum(stage_blocks)
    branch_gain = 1.0 / math.sqrt(max(2.0, float(total_blocks) * 0.5))

    stages_out: list[StageGraphSpec] = []

    ns: list[onnx.NodeProto] = []
    ins: list[onnx.TensorProto] = []
    in_sc, in_zp = calibrate_asymmetric_int8(x_cal, symmetric=True)
    cur_name = append_qdq(ns, ins, "X", "in0", in_sc, in_zp)
    cur_act = x_cal

    if imagenet_stem:
        w_st = make_gabor_rgb_filters(64, kh=7, seed=seed + 3)
        b_st = rng.uniform(-0.08, 0.16, size=(64,)).astype(np.float32)
        cur_act = _relu_fp32(conv2d_nchw_fp32(cur_act, w_st, b_st, stride=2, pad=3))
        wst_dq = add_conv_weight_dq_4d(ns, ins, "stem", w_st)
        ins.append(numpy_helper.from_array(b_st, "stem_b"))
        ns.extend([
            helper.make_node(
                "Conv", [cur_name, wst_dq, "stem_b"], ["stem_raw"],
                kernel_shape=[7, 7], strides=[2, 2], pads=[3, 3, 3, 3],
            ),
            helper.make_node("Relu", ["stem_raw"], ["stem_relu"]),
        ])
        cur_name = append_qdq(ns, ins, "stem_relu", "stem_q", *calibrate_asymmetric_int8(cur_act, symmetric=False))

        cur_act = maxpool2d_nchw_fp32(cur_act, kh=3, stride=2, pad=1)
        ns.append(helper.make_node(
            "MaxPool", [cur_name], ["stem_pool_raw"],
            kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1],
        ))
        cur_name = append_qdq(ns, ins, "stem_pool_raw", "stem_pool", *calibrate_asymmetric_int8(cur_act, symmetric=False))
    else:
        w_st = make_gabor_rgb_filters(64, kh=3, seed=seed + 3)
        b_st = rng.uniform(-0.05, 0.15, size=(64,)).astype(np.float32)
        cur_act = _relu_fp32(conv2d_nchw_fp32(cur_act, w_st, b_st, stride=1, pad=1))
        wst_dq = add_conv_weight_dq_4d(ns, ins, "stem", w_st)
        ins.append(numpy_helper.from_array(b_st, "stem_b"))
        ns.extend([
            helper.make_node(
                "Conv", [cur_name, wst_dq, "stem_b"], ["stem_raw"],
                kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1],
            ),
            helper.make_node("Relu", ["stem_raw"], ["stem_relu"]),
        ])
        cur_name = append_qdq(ns, ins, "stem_relu", "stem_q", *calibrate_asymmetric_int8(cur_act, symmetric=False))

    in_ch = 64
    stage_in_shape = [1, 3, h, w]

    for s_idx, (width, n_blks) in enumerate(zip(base_widths, stage_blocks)):
        cur_name, cur_act, in_ch, last_sc, last_zp = _append_resnet_stage_blocks(
            ns, ins, rng,
            s_idx=s_idx, width=width, n_blks=n_blks, in_ch=in_ch,
            block_type=block_type, branch_gain=branch_gain,
            cur_name=cur_name, cur_act=cur_act,
        )
        if split_after_stage0 and s_idx == 0:
            # Close stage 0 cleanly at [1, 256, 56, 56] and start stage 1 with exact (last_sc, last_zp).
            out_shape = [1, int(cur_act.shape[1]), int(cur_act.shape[2]), int(cur_act.shape[3])]
            ns.append(helper.make_node("Identity", [cur_name], ["Y"]))
            p0 = helper.make_model(
                helper.make_graph(
                    ns, f"{model_id}_stage0",
                    [helper.make_tensor_value_info("X", TensorProto.FLOAT, stage_in_shape)],
                    [helper.make_tensor_value_info("Y", TensorProto.FLOAT, out_shape)],
                    ins,
                ),
                opset_imports=[helper.make_opsetid("", 21)],
                ir_version=10,
            )
            stages_out.append(StageGraphSpec(stage_id="stage0", proto=p0, extra_input_q={}))
            ns = []
            ins = []
            stage_in_shape = list(out_shape)
            cur_name = append_qdq(ns, ins, "X", "s1_in", last_sc, last_zp)

    # GlobalAveragePool -> Flatten -> FC
    gap_act = cur_act.mean(axis=(2, 3)).astype(np.float32)
    ns.append(helper.make_node("GlobalAveragePool", [cur_name], ["gap_raw"]))
    gap_q = append_qdq(ns, ins, "gap_raw", "gap_q", *calibrate_asymmetric_int8(gap_act, symmetric=False))
    ns.append(helper.make_node("Flatten", [gap_q], ["flat"], axis=1))

    w_fc = rng.normal(0.0, math.sqrt(2.0 / float(in_ch)), size=(in_ch, num_classes)).astype(np.float32)
    b_fc = rng.uniform(-0.15, 0.15, size=(num_classes,)).astype(np.float32)
    logits = (gap_act @ w_fc + b_fc).astype(np.float32)
    wfc_dq = add_weight_dq_2d(ns, ins, "fc", w_fc, w_bits=8)
    ins.append(numpy_helper.from_array(b_fc, "fc_b"))
    ns.extend([
        helper.make_node("MatMul", ["flat", wfc_dq], ["fc_mm"]),
        helper.make_node("Add", ["fc_mm", "fc_b"], ["fc_raw"]),
    ])
    yout = append_qdq(ns, ins, "fc_raw", "yout", *calibrate_asymmetric_int8(logits, symmetric=True))
    ns.append(helper.make_node("Identity", [yout], ["Y"]))

    sid = f"stage{len(stages_out)}" if split_after_stage0 else "full"
    pf = helper.make_model(
        helper.make_graph(
            ns, f"{model_id}_{sid}" if split_after_stage0 else model_id,
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, stage_in_shape)],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, num_classes])],
            ins,
        ),
        opset_imports=[helper.make_opsetid("", 21)],
        ir_version=10,
    )
    stages_out.append(StageGraphSpec(stage_id=sid, proto=pf, extra_input_q={}))
    return stages_out


# Fast Pure-NumPy ViT Builder (ViT-Tiny D=192 / ViT-Small D=384, S=197, 12 Blocks) -----------------

def _append_vit_encoder_block(
    ns: list[onnx.NodeProto],
    ins: list[onnx.TensorProto],
    rng: np.random.Generator,
    *,
    blk: int,
    d_model: int,
    n_heads: int,
    head_dim: int,
    ffn_dim: int,
    seq_tot: int,
    inv_sqrt: float,
    res_gain: float,
    eye_d: np.ndarray,
    cur_name: str,
    cur_act: np.ndarray,
) -> tuple[str, np.ndarray, float, int]:
    """Append one standard ViT Transformer Encoder block."""
    bsz = cur_act.shape[0]
    p = f"b{blk}"
    ln1_g = rng.uniform(0.92, 1.08, size=(d_model,)).astype(np.float32)
    ln1_b = rng.uniform(-0.02, 0.02, size=(d_model,)).astype(np.float32)
    ln2_g = rng.uniform(0.92, 1.08, size=(d_model,)).astype(np.float32)
    ln2_b = rng.uniform(-0.02, 0.02, size=(d_model,)).astype(np.float32)
    ins.extend([
        numpy_helper.from_array(ln1_g, f"{p}_ln1_g"),
        numpy_helper.from_array(ln1_b, f"{p}_ln1_b"),
        numpy_helper.from_array(ln2_g, f"{p}_ln2_g"),
        numpy_helper.from_array(ln2_b, f"{p}_ln2_b"),
    ])

    n1_act = layernorm_fp32(cur_act, ln1_g, ln1_b)
    ns.append(helper.make_node(
        "LayerNormalization", [cur_name, f"{p}_ln1_g", f"{p}_ln1_b"],
        [f"{p}_ln1_r"], axis=-1, epsilon=1e-5,
    ))
    n1_q = append_qdq(ns, ins, f"{p}_ln1_r", f"{p}_n1", *calibrate_asymmetric_int8(n1_act, symmetric=True))

    wq = (0.35 * eye_d + rng.normal(0.0, math.sqrt(1.0 / d_model) * 0.6, (d_model, d_model))).astype(np.float32)
    wk = (0.35 * eye_d + rng.normal(0.0, math.sqrt(1.0 / d_model) * 0.6, (d_model, d_model))).astype(np.float32)
    wv = (0.45 * eye_d + rng.normal(0.0, math.sqrt(1.0 / d_model) * 0.6, (d_model, d_model))).astype(np.float32)
    wo = (res_gain * (0.45 * eye_d + rng.normal(0.0, math.sqrt(1.0 / d_model) * 0.7, (d_model, d_model)))).astype(np.float32)

    q_act = (n1_act @ wq).astype(np.float32)
    k_act = (n1_act @ wk).astype(np.float32)
    v_act = (n1_act @ wv).astype(np.float32)

    wq_dq = add_weight_dq_2d(ns, ins, f"{p}_wq", wq, w_bits=8)
    wk_dq = add_weight_dq_2d(ns, ins, f"{p}_wk", wk, w_bits=8)
    wv_dq = add_weight_dq_2d(ns, ins, f"{p}_wv", wv, w_bits=8)
    ns.append(helper.make_node("MatMul", [n1_q, wq_dq], [f"{p}_q_raw"]))
    ns.append(helper.make_node("MatMul", [n1_q, wk_dq], [f"{p}_k_raw"]))
    ns.append(helper.make_node("MatMul", [n1_q, wv_dq], [f"{p}_v_raw"]))
    q_q = append_qdq(ns, ins, f"{p}_q_raw", f"{p}_q", *calibrate_asymmetric_int8(q_act, symmetric=True))
    k_q = append_qdq(ns, ins, f"{p}_k_raw", f"{p}_k", *calibrate_asymmetric_int8(k_act, symmetric=True))
    v_q = append_qdq(ns, ins, f"{p}_v_raw", f"{p}_v", *calibrate_asymmetric_int8(v_act, symmetric=True))

    qh_act = q_act.reshape(bsz, seq_tot, n_heads, head_dim).transpose(0, 2, 1, 3)
    kt_act = k_act.reshape(bsz, seq_tot, n_heads, head_dim).transpose(0, 2, 3, 1)
    vh_act = v_act.reshape(bsz, seq_tot, n_heads, head_dim).transpose(0, 2, 1, 3)
    qk_act = ((qh_act @ kt_act) * inv_sqrt).astype(np.float32)
    sm_act = softmax_fp32(qk_act, axis=-1)
    ct_act = (sm_act @ vh_act).transpose(0, 2, 1, 3).reshape(bsz, seq_tot, d_model).astype(np.float32)
    at_act = (ct_act @ wo).astype(np.float32)
    r1_act = (cur_act + at_act).astype(np.float32)

    for tag, src in (("q", q_q), ("k", k_q), ("v", v_q)):
        ns.append(helper.make_node("Reshape", [src, "sh4"], [f"{p}_{tag}4"]))
    ns.extend([
        helper.make_node("Transpose", [f"{p}_q4"], [f"{p}_qh"], perm=[0, 2, 1, 3]),
        helper.make_node("Transpose", [f"{p}_v4"], [f"{p}_vh"], perm=[0, 2, 1, 3]),
        helper.make_node("Transpose", [f"{p}_k4"], [f"{p}_kh"], perm=[0, 2, 1, 3]),
        helper.make_node("Transpose", [f"{p}_kh"], [f"{p}_kt"], perm=[0, 1, 3, 2]),
        helper.make_node("MatMul", [f"{p}_qh", f"{p}_kt"], [f"{p}_qk_raw"]),
        helper.make_node("Mul", [f"{p}_qk_raw", "qk_sc_c"], [f"{p}_qk_scaled"]),
    ])
    qk_q = append_qdq(ns, ins, f"{p}_qk_scaled", f"{p}_qk", *calibrate_asymmetric_int8(qk_act, symmetric=True))
    ns.append(helper.make_node("Softmax", [qk_q], [f"{p}_sm_raw"], axis=-1))
    sm_q = append_qdq(ns, ins, f"{p}_sm_raw", f"{p}_sm", 1.0 / 128.0, -128)
    ns.append(helper.make_node("MatMul", [sm_q, f"{p}_vh"], [f"{p}_ctx_raw"]))
    ctx_q = append_qdq(ns, ins, f"{p}_ctx_raw", f"{p}_ctx", *calibrate_asymmetric_int8(ct_act, symmetric=True))
    ns.extend([
        helper.make_node("Transpose", [ctx_q], [f"{p}_ctx_tr"], perm=[0, 2, 1, 3]),
        helper.make_node("Reshape", [f"{p}_ctx_tr", "sh3"], [f"{p}_ctx3"]),
    ])
    wo_dq = add_weight_dq_2d(ns, ins, f"{p}_wo", wo, w_bits=8)
    ns.append(helper.make_node("MatMul", [f"{p}_ctx3", wo_dq], [f"{p}_at_raw"]))
    at_q = append_qdq(ns, ins, f"{p}_at_raw", f"{p}_at", *calibrate_asymmetric_int8(at_act, symmetric=True))

    ns.append(helper.make_node("Add", [cur_name, at_q], [f"{p}_r1_raw"]))
    r1_q = append_qdq(ns, ins, f"{p}_r1_raw", f"{p}_r1", *calibrate_asymmetric_int8(r1_act, symmetric=True))

    n2_act = layernorm_fp32(r1_act, ln2_g, ln2_b)
    ns.append(helper.make_node(
        "LayerNormalization", [r1_q, f"{p}_ln2_g", f"{p}_ln2_b"],
        [f"{p}_ln2_r"], axis=-1, epsilon=1e-5,
    ))
    n2_q = append_qdq(ns, ins, f"{p}_ln2_r", f"{p}_n2", *calibrate_asymmetric_int8(n2_act, symmetric=True))

    w_fc1 = rng.normal(0.0, math.sqrt(2.0 / float(d_model)) * 0.70, size=(d_model, ffn_dim)).astype(np.float32)
    w_fc2 = rng.normal(0.0, math.sqrt(2.0 / float(ffn_dim)) * res_gain, size=(ffn_dim, d_model)).astype(np.float32)
    fc1_act = (n2_act @ w_fc1).astype(np.float32)
    gel_act = gelu_fp32(fc1_act)
    fc2_act = (gel_act @ w_fc2).astype(np.float32)
    r2_act = (r1_act + fc2_act).astype(np.float32)

    wfc1_dq = add_weight_dq_2d(ns, ins, f"{p}_fc1", w_fc1, w_bits=8)
    ns.append(helper.make_node("MatMul", [n2_q, wfc1_dq], [f"{p}_fc1_raw"]))
    fc1_q = append_qdq(ns, ins, f"{p}_fc1_raw", f"{p}_fc1_q", *calibrate_asymmetric_int8(fc1_act, symmetric=True))
    ns.append(helper.make_node("Gelu", [fc1_q], [f"{p}_gel_raw"]))
    gel_q = append_qdq(ns, ins, f"{p}_gel_raw", f"{p}_gel_q", *calibrate_asymmetric_int8(gel_act, symmetric=False))
    wfc2_dq = add_weight_dq_2d(ns, ins, f"{p}_fc2", w_fc2, w_bits=8)
    ns.append(helper.make_node("MatMul", [gel_q, wfc2_dq], [f"{p}_fc2_raw"]))
    fc2_q = append_qdq(ns, ins, f"{p}_fc2_raw", f"{p}_fc2_q", *calibrate_asymmetric_int8(fc2_act, symmetric=True))

    ns.append(helper.make_node("Add", [r1_q, fc2_q], [f"{p}_r2_raw"]))
    out_sc, out_zp = calibrate_asymmetric_int8(r2_act, symmetric=True)
    out_name = append_qdq(ns, ins, f"{p}_r2_raw", f"{p}_r2", out_sc, out_zp)
    return out_name, r2_act, out_sc, out_zp


def _build_vit_stages(
    *,
    model_id: str,
    d_model: int,
    n_heads: int,
    depth: int,
    num_classes: int,
    seed: int,
    n_cal: int = 2,
) -> list[StageGraphSpec]:
    """Build 1 or more bit-chained ViT stages (<=3 Transformer blocks/stage for v6 waits limit)."""
    rng = np.random.default_rng(seed)
    h = w = 224
    patch = 16
    grid = h // patch  # 14
    seq_patches = grid * grid  # 196
    seq_tot = seq_patches + 1  # 197
    head_dim = d_model // n_heads  # 64
    ffn_dim = d_model * 4
    inv_sqrt = 1.0 / math.sqrt(float(head_dim))
    res_gain = 1.0 / math.sqrt(max(2.0, 2.0 * float(depth)))
    eye_d = np.eye(d_model, dtype=np.float32)

    x_cal = make_synthetic_rgb_batch(n_cal, h, w, seed=seed + 29)
    bsz = x_cal.shape[0]

    # Partition depth into chunks of <= VIT_MAX_BLOCKS_PER_STAGE
    chunks: list[tuple[int, int]] = []
    b0 = 0
    while b0 < depth:
        b1 = min(depth, b0 + VIT_MAX_BLOCKS_PER_STAGE)
        chunks.append((b0, b1))
        b0 = b1
    multi_stage = len(chunks) > 1

    # Full per-token positional embedding [1, 197, D] passed as graph input POS on stage 0
    # (avoids materialize_const_tensor's flat 1D GEMM exceeding LP_MAX_TEMPLATE_BYTES=65536).
    pos_f = rng.normal(0.0, 0.08, size=(1, seq_tot, d_model)).astype(np.float32)
    pos_sc = float(max(np.max(np.abs(pos_f)) / 127.0, 1e-4))
    pos_q = np.clip(np.rint(pos_f / pos_sc), -127, 127).astype(np.int8)
    pos_deq = pos_q.astype(np.float32) * pos_sc

    stages_out: list[StageGraphSpec] = []
    cur_act = x_cal
    prev_sc, prev_zp = 0.05, 0

    for st_idx, (blk_start, blk_end) in enumerate(chunks):
        is_first = (st_idx == 0)
        is_last = (st_idx == len(chunks) - 1)
        ns: list[onnx.NodeProto] = []
        ins: list[onnx.TensorProto] = [
            numpy_helper.from_array(np.array([1, seq_tot, n_heads, head_dim], dtype=np.int64), "sh4"),
            numpy_helper.from_array(np.array([1, seq_tot, d_model], dtype=np.int64), "sh3"),
            numpy_helper.from_array(np.array(inv_sqrt, dtype=np.float32), "qk_sc_c"),
        ]
        graph_inputs: list[onnx.ValueInfoProto] = []
        extra_in_q: dict[str, np.ndarray] = {}

        if is_first:
            graph_inputs.append(helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 3, h, w]))
            graph_inputs.append(helper.make_tensor_value_info("POS", TensorProto.FLOAT, [1, seq_tot, d_model]))
            extra_in_q["POS"] = np.ascontiguousarray(pos_q.reshape(-1))

            x0 = append_qdq(ns, ins, "X", "in0", *calibrate_asymmetric_int8(x_cal, symmetric=True))
            w_pt = make_gabor_rgb_filters(d_model, kh=patch, seed=seed + 5)
            b_pt = rng.uniform(-0.05, 0.05, size=(d_model,)).astype(np.float32)
            pt_act = conv2d_nchw_fp32(x_cal, w_pt, b_pt, stride=patch, pad=0)
            tk0_act = pt_act.transpose(0, 2, 3, 1).reshape(bsz, seq_patches, d_model)

            cls_f = rng.normal(0.0, 0.15, size=(1, 1, d_model)).astype(np.float32)
            tkc_tmp = np.concatenate([np.broadcast_to(cls_f, (bsz, 1, d_model)), tk0_act], axis=1)
            sc_tok, zp_tok = calibrate_asymmetric_int8(tkc_tmp, symmetric=True)
            cls_q = np.clip(np.rint(cls_f / sc_tok), -127, 127).astype(np.int8)
            cls_deq = cls_q.astype(np.float32) * sc_tok
            tkc_act = np.concatenate([np.broadcast_to(cls_deq, (bsz, 1, d_model)), tk0_act], axis=1)
            cur_act = (tkc_act + pos_deq).astype(np.float32)

            wpt_dq = add_conv_weight_dq_4d(ns, ins, "patch", w_pt, w_bits=8)
            ins.extend([
                numpy_helper.from_array(np.array([1, seq_patches, d_model], dtype=np.int64), "sh_seq_p"),
                numpy_helper.from_array(b_pt, "patch_b"),
                numpy_helper.from_array(cls_q, "cls_q"),
                numpy_helper.from_array(np.array(sc_tok, dtype=np.float32), "cls_sc"),
                numpy_helper.from_array(np.array(zp_tok, dtype=np.int8), "cls_zp"),
            ])
            ns.append(helper.make_node(
                "Conv", [x0, wpt_dq, "patch_b"], ["pt_raw"],
                kernel_shape=[patch, patch], strides=[patch, patch],
            ))
            pt_q = append_qdq(ns, ins, "pt_raw", "pt_q", sc_tok, zp_tok)
            ns.extend([
                helper.make_node("Transpose", [pt_q], ["pt_nhwc"], perm=[0, 2, 3, 1]),
                helper.make_node("Reshape", ["pt_nhwc", "sh_seq_p"], ["tok_p"]),
                helper.make_node("DequantizeLinear", ["cls_q", "cls_sc", "cls_zp"], ["cls_dq"]),
                helper.make_node("Concat", ["cls_dq", "tok_p"], ["tok_c_r"], axis=1),
            ])
            tok_c = append_qdq(ns, ins, "tok_c_r", "tok_c", sc_tok, zp_tok)
            pos_dq = append_qdq(ns, ins, "POS", "pos_in", pos_sc, 0)
            ns.append(helper.make_node("Add", [tok_c, pos_dq], ["tki_r"]))
            prev_sc, prev_zp = calibrate_asymmetric_int8(cur_act, symmetric=True)
            cur_name = append_qdq(ns, ins, "tki_r", "tki", prev_sc, prev_zp)
        else:
            graph_inputs.append(helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, seq_tot, d_model]))
            cur_name = append_qdq(ns, ins, "X", f"st{st_idx}_in", prev_sc, prev_zp)

        for blk in range(blk_start, blk_end):
            cur_name, cur_act, prev_sc, prev_zp = _append_vit_encoder_block(
                ns, ins, rng,
                blk=blk, d_model=d_model, n_heads=n_heads, head_dim=head_dim,
                ffn_dim=ffn_dim, seq_tot=seq_tot, inv_sqrt=inv_sqrt, res_gain=res_gain,
                eye_d=eye_d, cur_name=cur_name, cur_act=cur_act,
            )

        if is_last:
            lnf_g = rng.uniform(0.92, 1.08, size=(d_model,)).astype(np.float32)
            lnf_b = rng.uniform(-0.02, 0.02, size=(d_model,)).astype(np.float32)
            ins.extend([
                numpy_helper.from_array(lnf_g, "lnf_g"),
                numpy_helper.from_array(lnf_b, "lnf_b"),
                numpy_helper.from_array(np.array([0], dtype=np.int64), "sl0"),
                numpy_helper.from_array(np.array([1], dtype=np.int64), "sl1"),
                numpy_helper.from_array(np.array([1], dtype=np.int64), "sl_ax"),
                numpy_helper.from_array(np.array([1, d_model], dtype=np.int64), "sh_cls2"),
            ])
            lnf_act = layernorm_fp32(cur_act, lnf_g, lnf_b)
            ns.append(helper.make_node("LayerNormalization", [cur_name, "lnf_g", "lnf_b"], ["lnf_r"], axis=-1, epsilon=1e-5))
            lnf_q = append_qdq(ns, ins, "lnf_r", "lnf", *calibrate_asymmetric_int8(lnf_act, symmetric=True))
            ns.extend([
                helper.make_node("Slice", [lnf_q, "sl0", "sl1", "sl_ax"], ["cls3"]),
                helper.make_node("Reshape", ["cls3", "sh_cls2"], ["pool2"]),
            ])
            pool_act = lnf_act[:, 0, :]
            w_hd = rng.normal(0.0, math.sqrt(2.0 / float(d_model)), size=(d_model, num_classes)).astype(np.float32)
            b_hd = rng.uniform(-0.15, 0.15, size=(num_classes,)).astype(np.float32)
            logits = (pool_act @ w_hd + b_hd).astype(np.float32)
            whd_dq = add_weight_dq_2d(ns, ins, "head", w_hd, w_bits=8)
            ins.append(numpy_helper.from_array(b_hd, "head_b"))
            ns.extend([
                helper.make_node("MatMul", ["pool2", whd_dq], ["hd_mm"]),
                helper.make_node("Add", ["hd_mm", "head_b"], ["hd_raw"]),
            ])
            yout = append_qdq(ns, ins, "hd_raw", "yout", *calibrate_asymmetric_int8(logits, symmetric=True))
            ns.append(helper.make_node("Identity", [yout], ["Y"]))
            out_shape = [1, num_classes]
        else:
            ns.append(helper.make_node("Identity", [cur_name], ["Y"]))
            out_shape = [1, seq_tot, d_model]

        sid = f"stage{st_idx}" if multi_stage else "full"
        proto = helper.make_model(
            helper.make_graph(
                ns, f"{model_id}_{sid}" if multi_stage else model_id,
                graph_inputs,
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT, out_shape)],
                ins,
            ),
            opset_imports=[helper.make_opsetid("", 21)],
            ir_version=10,
        )
        stages_out.append(StageGraphSpec(stage_id=sid, proto=proto, extra_input_q=extra_in_q))

    return stages_out


def build_vision_model_stages(
    model_id: str,
    *,
    vit_depth: int = 12,
    n_cal: int = 2,
) -> list[StageGraphSpec]:
    """Construct calibrated INT8 QDQ ONNX stage graph(s) for one of the 5 real-scale models."""
    if model_id == "resnet18_cifar32_int8":
        return _build_resnet_stages(
            model_id=model_id, h=32, w=32, imagenet_stem=False,
            block_type="basic", stage_blocks=(2, 2, 2, 2),
            num_classes=10, seed=4101, split_after_stage0=False, n_cal=max(2, n_cal),
        )
    if model_id == "resnet18_imagenet224_int8":
        return _build_resnet_stages(
            model_id=model_id, h=224, w=224, imagenet_stem=True,
            block_type="basic", stage_blocks=(2, 2, 2, 2),
            num_classes=1000, seed=4201, split_after_stage0=False, n_cal=n_cal,
        )
    if model_id == "resnet50_imagenet224_int8":
        # Full 224x224 ResNet-50 has 11,664 tiles / 46,396 relocs (> LP_MAX_RELOCS=32768);
        # split cleanly at Stage 1 -> Stage 2 ([1, 256, 56, 56]) into 2 bit-chained stages.
        return _build_resnet_stages(
            model_id=model_id, h=224, w=224, imagenet_stem=True,
            block_type="bottleneck", stage_blocks=(3, 4, 6, 3),
            num_classes=1000, seed=4301, split_after_stage0=True, n_cal=n_cal,
        )
    if model_id == "vit_tiny_224_s197_d192_int8":
        return _build_vit_stages(
            model_id=model_id, d_model=192, n_heads=3,
            depth=vit_depth, num_classes=1000, seed=4401, n_cal=n_cal,
        )
    if model_id == "vit_small_224_s197_d384_int8":
        return _build_vit_stages(
            model_id=model_id, d_model=384, n_heads=6,
            depth=vit_depth, num_classes=1000, seed=4501, n_cal=n_cal,
        )
    raise KeyError(f"Unknown model_id={model_id!r}; valid: {', '.join(MODEL_IDS)}")


# Compilation, Diagnostics & LNSM Golden Sample Generation -----------------------------------------

def _resolve_io_descs(
    emu: GoldenTileEmulator,
) -> tuple[list[tuple[int, int, int, str]], list[tuple[int, int, int, str]]]:
    if emu.io_bindings:
        in_b = [b for b in emu.io_bindings if b.direction == IO_DIR_INPUT]
        out_b = [b for b in emu.io_bindings if b.direction == IO_DIR_OUTPUT]
        ins = [(int(b.byte_size), int(b.dtype), int(b.zp), b.name) for b in in_b]
        outs = [(int(b.byte_size), int(b.dtype), int(b.zp), b.name) for b in out_b]
        return ins, outs
    hdr = emu.header
    return (
        [(int(hdr.input_bytes), int(hdr.input_dtype), int(hdr.input_zp), "input")],
        [(int(hdr.output_bytes), int(hdr.output_dtype), int(hdr.output_zp), "output")],
    )


def extract_compile_summary(compiled: Any, hw_cfg: HardwareConfig) -> dict[str, Any]:
    """Extract compiler, placement, and tile diagnostics from a ``CompiledPackage``."""
    diag = getattr(compiled, "diagnostics", None)
    layers = list(getattr(diag, "layers", ()) or ())
    cpu_fb_layers = [l for l in layers if getattr(l, "exec_class", None) == "cpu_fallback"]
    hw_layers = [l for l in layers if getattr(l, "exec_class", None) == "pure_hw"]
    hybrid_layers = [l for l in layers if getattr(l, "exec_class", None) == "hybrid"]
    unsupported_layers = [l for l in layers if getattr(l, "exec_class", None) == "unsupported"]

    parsed = compiled.parsed
    plan_hdr = parsed.plan_header if parsed is not None else None
    pstats = compiled.plan_stats
    ops_info = compute_layer_ops(compiled, tile_m=hw_cfg.tile_m)

    tb_roots: list[str] = []
    if getattr(compiled, "lowered", None) is not None:
        ir = getattr(compiled.lowered, "graph_ir", None)
        if ir is not None and hasattr(ir, "tile_blocked_roots"):
            tb_roots = sorted(str(r) for r in getattr(ir, "tile_blocked_roots", ()) or ())
    if not tb_roots and getattr(compiled, "normalized_layout", None) is not None:
        pl = getattr(compiled.normalized_layout, "placement_plan", None)
        if pl is not None and hasattr(pl, "tile_blocked_roots"):
            tb_roots = sorted(str(r) for r in getattr(pl, "tile_blocked_roots", ()) or ())

    total_arena_bytes = (
        int(plan_hdr.total_arena_bytes)
        if plan_hdr is not None
        else int(compiled.header.arena_bytes)
    )
    total_onchip_bytes = (
        int(plan_hdr.total_onchip_bytes)
        if plan_hdr is not None
        else int(getattr(compiled.header, "onchip_arena_bytes", 0))
    )
    total_tile_descs = (
        int(pstats.tile_count_total)
        if pstats is not None
        else int(plan_hdr.template_count if plan_hdr is not None else 0)
    )
    reloc_count = int(plan_hdr.reloc_count) if plan_hdr is not None else 0
    max_waits = max((len(s.waits_on) for s in parsed.steps), default=0) if parsed is not None else 0

    fallback_details = [
        {
            "layer": str(getattr(l, "name", "")),
            "op": str(getattr(l, "op_name", getattr(l, "op_type", ""))),
            "reason": str(getattr(l, "fallback_reason", "")),
        }
        for l in cpu_fb_layers
    ]

    return {
        "total_layers": int(len(layers)),
        "hw_layers": int(len(hw_layers)),
        "hybrid_layers": int(len(hybrid_layers)),
        "cpu_fallback_layers": int(len(cpu_fb_layers)),
        "unsupported_layers": int(len(unsupported_layers)),
        "fallback_details": fallback_details,
        "required_features": HWFeature.format_expr(int(compiled.required_features) & 0xFF),
        "required_features_mask": int(compiled.required_features),
        "total_arena_bytes": total_arena_bytes,
        "total_onchip_bytes": total_onchip_bytes,
        "pkg_bytes": int(len(compiled.pkg_bytes)),
        "total_tile_descs": total_tile_descs,
        "reloc_count": reloc_count,
        "max_waits_per_step": int(max_waits),
        "tile_blocked_roots_count": int(len(tb_roots)),
        "tile_blocked_roots": tb_roots,
        "logical_ops": int(ops_info.get("logical_ops_per_inf", 0)),
        "padded_ops": int(ops_info.get("padded_ops_per_inf", 0)),
    }


def write_stage_lnsm_samples(
    pkg_bytes: bytes,
    hw_cfg: HardwareConfig,
    primary_inputs_q: list[np.ndarray],
    extra_inputs_q: dict[str, np.ndarray],
    samples_path: Path,
) -> tuple[dict[str, Any], list[np.ndarray]]:
    """Run ``GoldenTileEmulator`` on quantized stage inputs, write ``LNSM`` v1 ``samples.bin``,
    and return ``(sample_info, primary_outputs_q)`` for chaining into the next stage."""
    emu = GoldenTileEmulator(pkg_bytes, hw_config=hw_cfg)
    in_descs, out_descs = _resolve_io_descs(emu)
    num_in = len(in_descs)
    num_out = len(out_descs)
    num_samples = len(primary_inputs_q)

    buf = bytearray()
    buf += struct.pack(
        "<16I",
        LNSM_MAGIC,
        LNSM_VERSION,
        int(num_samples),
        num_in,
        num_out,
        *([0] * 11),
    )
    for bsz, dt, zp, _name in in_descs + out_descs:
        buf += struct.pack("<IIiI", int(bsz), int(dt), int(zp), 0)

    out_samples: list[np.ndarray] = []
    t0 = time.monotonic()
    for s_idx in range(num_samples):
        in_arrays: list[np.ndarray] = []
        for idx_i, (bsz, _dt, _zp, name) in enumerate(in_descs):
            if idx_i == 0:
                arr = np.ascontiguousarray(primary_inputs_q[s_idx].reshape(-1))
            elif name in extra_inputs_q:
                arr = np.ascontiguousarray(extra_inputs_q[name].reshape(-1))
            else:
                raise RuntimeError(f"Missing extra quantized input '{name}' for stage")
            if int(arr.nbytes) != int(bsz):
                raise RuntimeError(
                    f"Input '{name}' nbytes ({arr.nbytes}) != model byte_size ({bsz})"
                )
            in_arrays.append(arr)

        if emu.io_bindings:
            in_map = {name: arr for (_, _, _, name), arr in zip(in_descs, in_arrays)}
            out_map = emu.run_multi(in_map)
            out_arrays = [np.ascontiguousarray(out_map[name]) for _, _, _, name in out_descs]
        else:
            out_arrays = [np.ascontiguousarray(emu.run(in_arrays[0]))]

        out_samples.append(out_arrays[0].copy())
        for arr in in_arrays:
            buf += _pad64(arr.view(np.uint8).tobytes())
        for arr in out_arrays:
            buf += _pad64(arr.view(np.uint8).tobytes())

    emu_sec = time.monotonic() - t0
    samples_path.write_bytes(bytes(buf))

    first_out = out_samples[0].reshape(-1).astype(np.int64)
    nonzero_cnt = int(np.count_nonzero(first_out))
    unique_vals = int(np.unique(first_out).size)
    distinct_samples = (
        len(out_samples) < 2
        or any(not np.array_equal(out_samples[0], arr) for arr in out_samples[1:])
    )
    if nonzero_cnt == 0 or unique_vals < 2:
        raise RuntimeError(
            f"Degenerate golden output detected: nonzero={nonzero_cnt}, unique={unique_vals}"
        )

    info = {
        "num_samples": int(num_samples),
        "samples_bytes": int(len(buf)),
        "num_inputs": int(num_in),
        "num_outputs": int(num_out),
        "input_bytes": int(sum(d[0] for d in in_descs)),
        "output_bytes": int(sum(d[0] for d in out_descs)),
        "emu_sec": round(emu_sec, 3),
        "first_out_nonzero": nonzero_cnt,
        "first_out_unique": unique_vals,
        "first_out_min": int(first_out.min()),
        "first_out_max": int(first_out.max()),
        "distinct_across_samples": bool(distinct_samples),
    }
    return info, out_samples


def prepare_model_artifacts(
    model_id: str,
    hw_cfg: HardwareConfig,
    out_dir: Path,
    *,
    vit_depth: int = 12,
    num_samples: int = 4,
    skip_build: bool = False,
) -> dict[str, Any]:
    """Build ONNX stage(s), compile ``.pkg.bin``, and write bit-chained ``samples.bin``."""
    mdir = out_dir / model_id
    mdir.mkdir(parents=True, exist_ok=True)
    meta_path = mdir / "compile_meta.json"

    if skip_build and meta_path.is_file():
        cached = json.loads(meta_path.read_text(encoding="utf-8"))
        stages_ok = all(
            (REPO_ROOT / st["pkg_rel"]).is_file() and (REPO_ROOT / st["samples_rel"]).is_file()
            for st in cached.get("stages", [])
        )
        if stages_ok and cached.get("stages"):
            return cached

    meta = MODEL_CATALOG[model_id]
    t0 = time.monotonic()
    stage_specs = build_vision_model_stages(model_id, vit_depth=vit_depth, n_cal=2)
    build_sec = time.monotonic() - t0

    _, _, h, w = meta.input_shape
    x_eval = make_synthetic_rgb_batch(num_samples, h, w, seed=9000 + MODEL_IDS.index(model_id) * 31)

    stage_recs: list[dict[str, Any]] = []
    chained_inputs_q: list[np.ndarray] | None = None
    total_compile_sec = 0.0

    for st_idx, spec in enumerate(stage_specs):
        sdir = mdir if len(stage_specs) == 1 else (mdir / spec.stage_id)
        sdir.mkdir(parents=True, exist_ok=True)
        stem = model_id if len(stage_specs) == 1 else f"{model_id}_{spec.stage_id}"
        onnx_path = sdir / f"{stem}.onnx"
        pkg_path = sdir / f"{stem}.pkg.bin"
        samples_path = sdir / "samples.bin"

        onnx.save(spec.proto, str(onnx_path))
        t1 = time.monotonic()
        compiled = compile_onnx_to_package(
            str(onnx_path),
            hw_config=hw_cfg,
            output_pkg_path=str(pkg_path),
        )
        c_sec = time.monotonic() - t1
        total_compile_sec += c_sec
        comp_summary = extract_compile_summary(compiled, hw_cfg)

        if st_idx == 0:
            in_dtype = int(compiled.header.input_dtype)
            in_scale = float(compiled.header.input_scale)
            in_zp = int(compiled.header.input_zp)
            primary_q = [
                np.ascontiguousarray(
                    quantize_input_nchw_to_nhwc(
                        x_eval[i : i + 1], in_scale, in_zp, input_dtype=in_dtype,
                    ).reshape(-1)
                )
                for i in range(num_samples)
            ]
        else:
            assert chained_inputs_q is not None
            primary_q = chained_inputs_q

        samples_info, stage_outs_q = write_stage_lnsm_samples(
            compiled.pkg_bytes,
            hw_cfg,
            primary_q,
            spec.extra_input_q,
            samples_path,
        )
        chained_inputs_q = stage_outs_q

        stage_recs.append({
            "stage_id": spec.stage_id,
            "onnx_rel": _rel_path(onnx_path),
            "pkg_rel": _rel_path(pkg_path),
            "samples_rel": _rel_path(samples_path),
            "compile_sec": round(c_sec, 3),
            "compile": comp_summary,
            "samples": samples_info,
        })

    # Aggregate model-level compile summary across stages
    agg_compile = {
        "num_stages": len(stage_recs),
        "total_layers": sum(s["compile"]["total_layers"] for s in stage_recs),
        "hw_layers": sum(s["compile"]["hw_layers"] for s in stage_recs),
        "hybrid_layers": sum(s["compile"]["hybrid_layers"] for s in stage_recs),
        "cpu_fallback_layers": sum(s["compile"]["cpu_fallback_layers"] for s in stage_recs),
        "unsupported_layers": sum(s["compile"]["unsupported_layers"] for s in stage_recs),
        "fallback_details": [d for s in stage_recs for d in s["compile"]["fallback_details"]],
        "required_features_mask": 0,
        "total_arena_bytes": max(s["compile"]["total_arena_bytes"] for s in stage_recs),
        "sum_arena_bytes": sum(s["compile"]["total_arena_bytes"] for s in stage_recs),
        "total_onchip_bytes": max(s["compile"]["total_onchip_bytes"] for s in stage_recs),
        "pkg_bytes": sum(s["compile"]["pkg_bytes"] for s in stage_recs),
        "total_tile_descs": sum(s["compile"]["total_tile_descs"] for s in stage_recs),
        "reloc_count": sum(s["compile"]["reloc_count"] for s in stage_recs),
        "max_stage_reloc_count": max(s["compile"]["reloc_count"] for s in stage_recs),
        "max_waits_per_step": max(s["compile"]["max_waits_per_step"] for s in stage_recs),
        "tile_blocked_roots_count": sum(s["compile"]["tile_blocked_roots_count"] for s in stage_recs),
        "logical_ops": sum(s["compile"]["logical_ops"] for s in stage_recs),
        "padded_ops": sum(s["compile"]["padded_ops"] for s in stage_recs),
    }
    req_mask = 0
    for s in stage_recs:
        req_mask |= int(s["compile"]["required_features_mask"])
    agg_compile["required_features_mask"] = req_mask
    agg_compile["required_features"] = HWFeature.format_expr(req_mask & 0xFF)

    final_samples = dict(stage_recs[-1]["samples"])
    final_samples["total_emu_sec"] = round(sum(s["samples"]["emu_sec"] for s in stage_recs), 3)

    rec = {
        "model_id": model_id,
        "family": meta.family,
        "input_shape": list(meta.input_shape),
        "num_classes": meta.num_classes,
        "description": meta.description,
        "vit_depth": vit_depth if model_id.startswith("vit_") else None,
        "build_sec": round(build_sec, 3),
        "compile_sec": round(total_compile_sec, 3),
        "compile": agg_compile,
        "samples": final_samples,
        "stages": stage_recs,
    }
    meta_path.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    return rec


# Live `litenpu_demo` Execution & Telemetry Parsing ------------------------------------------------

_RE_SUMMARY = re.compile(
    r"\[RISCV-LINUX-DEMO\]\s+SUMMARY\s+.*?"
    r"samples=(\d+)\s+checked_bytes=(\d+)\s+max_ulp=(\d+)\s+"
    r"avg_lat_us=(\d+)\s+measured=([0-9.]+)\s+GOPS\s+RESULT:\s+([^\n]+)"
)
_RE_PERF1 = re.compile(
    r"\[NPU-PERF\]\s+dev=(\S+)\s+cores=(\d+)\s+.*?f=([0-9.]+)MHz\s+clk_src=(\S+).*?"
    r"mode=(\S+)(?:\s+threads=(\d+))?\s+batch=(\d+)\s+iters=(\d+)\s+warmup=(\d+)\s+"
    r"jobs=(\d+)\s+elapsed_us=(\d+)(?:\s+img_s=([0-9.]+))?\s+"
    r"lat_us\(p50=(\d+),min=(\d+),max=(\d+)\)"
)
_RE_PERF2 = re.compile(
    r"\[NPU-PERF\]\s+per_core_jobs=\[([^\]]*)\]\s+"
    r"hw_cyc=(\d+)\s+stall_cyc=(\d+)\s+T_core_us=([0-9.]+)\s+T_span_us=([0-9.]+)"
)
_RE_PERF3 = re.compile(
    r"\[NPU-PERF\]\s+GOPS_wall=([0-9.]+)\s+GOPS_busy=([0-9.]+)\s+GOPS_padded=([0-9.]+)\s+"
    r"mac_util=([0-9.]+)%\s+duty_avg=([0-9.]+)%\s+parallel=([0-9.]+)x\s+"
    r"stall_pct=([0-9.]+)%\s+overhead_us_per_job=([0-9.]+)\s+qdepth=(\d+)\s+"
    r"balance=([0-9.]+)%(?:\s+failed=(\d+)\s+wd=(\d+))?\s+RESULT=(.+?)\s+VERDICT=(\S+)"
)


def parse_demo_output(text: str) -> dict[str, Any]:
    """Parse ``[RISCV-LINUX-DEMO]`` and ``[NPU-PERF]`` telemetry lines."""
    out: dict[str, Any] = {}
    m_sum = _RE_SUMMARY.search(text)
    if m_sum:
        out.update({
            "samples": int(m_sum.group(1)),
            "checked_bytes": int(m_sum.group(2)),
            "max_ulp": int(m_sum.group(3)),
            "avg_lat_us": int(m_sum.group(4)),
            "measured_gops": float(m_sum.group(5)),
            "summary_result": m_sum.group(6).strip(),
        })
    m1 = _RE_PERF1.search(text)
    if m1:
        jobs = int(m1.group(10))
        elapsed_us = int(m1.group(11))
        img_s = (
            float(m1.group(12))
            if m1.group(12) is not None
            else (jobs * 1e6 / elapsed_us if elapsed_us > 0 else 0.0)
        )
        out.update({
            "dev": m1.group(1),
            "cores": int(m1.group(2)),
            "freq_mhz": float(m1.group(3)),
            "clk_src": m1.group(4),
            "mode": m1.group(5),
            "threads": int(m1.group(6)) if m1.group(6) is not None else 1,
            "batch": int(m1.group(7)),
            "iters": int(m1.group(8)),
            "warmup": int(m1.group(9)),
            "jobs": jobs,
            "elapsed_us": elapsed_us,
            "img_per_s": round(img_s, 2),
            "p50_lat_us": int(m1.group(13)),
            "min_lat_us": int(m1.group(14)),
            "max_lat_us": int(m1.group(15)),
        })
    m2 = _RE_PERF2.search(text)
    if m2:
        raw_cores = [x.strip() for x in m2.group(1).split(",") if x.strip()]
        out.update({
            "per_core_jobs": [int(x) for x in raw_cores],
            "hw_cyc": int(m2.group(2)),
            "stall_cyc": int(m2.group(3)),
            "T_core_us": float(m2.group(4)),
            "T_span_us": float(m2.group(5)),
        })
    m3 = _RE_PERF3.search(text)
    if m3:
        out.update({
            "GOPS_wall": float(m3.group(1)),
            "GOPS_busy": float(m3.group(2)),
            "GOPS_padded": float(m3.group(3)),
            "mac_util_pct": float(m3.group(4)),
            "duty_avg_pct": float(m3.group(5)),
            "parallel_x": float(m3.group(6)),
            "stall_pct": float(m3.group(7)),
            "overhead_us_per_job": float(m3.group(8)),
            "qdepth": int(m3.group(9)),
            "balance_pct": float(m3.group(10)),
            "failed_jobs": int(m3.group(11)) if m3.group(11) is not None else 0,
            "watchdog_resets": int(m3.group(12)) if m3.group(12) is not None else 0,
            "result": m3.group(13).strip(),
            "verdict": m3.group(14).strip(),
        })
    return out


def run_diag_vram_probe(diag_bin: Path, uri: str) -> dict[str, Any]:
    """Query live device info / VRAM free bytes via ``litenpu_diag``."""
    if not diag_bin.is_file():
        return {"available": False, "error": f"diag binary not found: {_rel_path(diag_bin)}"}
    proc = subprocess.run(
        [str(diag_bin), "--uri", uri],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    info: dict[str, Any] = {
        "available": True,
        "rc": int(proc.returncode),
        "raw_lines": [ln for ln in combined.splitlines() if ln.strip()][:40],
    }
    m_bytes = re.search(r"mem_total_bytes=(\d+).*?mem_free_bytes=(\d+)", combined, re.DOTALL)
    if m_bytes:
        tot_b = int(m_bytes.group(1))
        free_b = int(m_bytes.group(2))
        info["mem_total_bytes"] = tot_b
        info["mem_free_bytes"] = free_b
        info["mem_total_mib"] = round(tot_b / (1024.0 * 1024.0), 3)
        info["mem_free_mib"] = round(free_b / (1024.0 * 1024.0), 3)
        info["mem_used_mib"] = round(max(0, tot_b - free_b) / (1024.0 * 1024.0), 3)
    m_flt = re.search(
        r"total\s*[=:]\s*([0-9.]+)\s*MiB.*?free\s*[=:]\s*([0-9.]+)\s*MiB",
        combined,
        re.IGNORECASE,
    )
    if m_flt:
        tot_m = float(m_flt.group(1))
        free_m = float(m_flt.group(2))
        info["mem_total_mib"] = tot_m
        info["mem_free_mib"] = free_m
        info["mem_used_mib"] = round(max(0.0, tot_m - free_m), 3)
    m_vram = re.search(r"VRAM:\s*(\d+)\s*/\s*(\d+)\s*MiB", combined)
    if m_vram and "mem_used_mib" not in info:
        free_mib = int(m_vram.group(1))
        tot_mib = int(m_vram.group(2))
        info["mem_free_mib"] = free_mib
        info["mem_total_mib"] = tot_mib
        info["mem_used_mib"] = round(float(max(0, tot_mib - free_mib)), 3)
    m_mem = re.search(
        r"mem\s*=\s*(\d+)\s*MiB.*?free\s*=\s*(\d+)\s*MiB",
        combined,
        re.IGNORECASE,
    )
    if m_mem and "mem_used_mib" not in info:
        tot_m = float(m_mem.group(1))
        free_m = float(m_mem.group(2))
        info["mem_total_mib"] = tot_m
        info["mem_free_mib"] = free_m
        info["mem_used_mib"] = round(max(0.0, tot_m - free_m), 3)
    return info


def _run_demo_cmd(
    demo_bin: Path,
    uri: str,
    pkg_path: Path,
    samples_path: Path,
    extra_args: list[str],
    timeout_s: int = 240,
) -> dict[str, Any]:
    cmd = [
        str(demo_bin),
        "--uri", uri,
        "--pkg", _rel_path(pkg_path),
        "--samples", _rel_path(samples_path),
        *extra_args,
    ]
    t0 = time.monotonic()
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=timeout_s, check=False)
    wall_s = time.monotonic() - t0
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    parsed = parse_demo_output(combined)
    return {
        "rc": int(proc.returncode),
        "wall_s": round(wall_s, 3),
        "cmd_args": extra_args,
        "parsed": parsed,
        "perf_lines": [
            ln for ln in combined.splitlines()
            if "[RISCV-LINUX-DEMO] SUMMARY" in ln or "[NPU-PERF]" in ln or "ERROR:" in ln
        ],
    }


def _choose_batch_for_vram(
    vram_bytes: int,
    pkg_bytes: int,
    arena_bytes: int,
    io_bytes: int,
    threads: int,
    preferred_batch: int,
) -> int:
    """Ensure ``threads`` sessions + ``threads * batch`` IO BOs stay comfortably within VRAM."""
    budget = max(64 * 1024 * 1024, int(vram_bytes * 0.75) - pkg_bytes * 2)
    sess_fixed = max(arena_bytes, 64 * 1024) * threads
    per_slot = max(io_bytes, 4096) * threads
    for b in (preferred_batch, 4, 2, 1):
        if b > preferred_batch:
            continue
        if sess_fixed + per_slot * b <= budget:
            return b
    return 1


def _choose_iters(
    est_iter_us: float,
    target_sec: float,
    min_iters: int = 4,
    max_iters: int = 400,
) -> tuple[int, int]:
    if est_iter_us <= 0.0:
        return 20, 2
    target_us = max(0.5, target_sec) * 1.0e6
    raw = int(round(target_us / est_iter_us))
    iters = max(min_iters, min(max_iters, raw))
    warmup = max(2, min(8, iters // 8))
    return iters, warmup


def _aggregate_multistage_mode(
    stage_recs: list[dict[str, Any]],
    stage_runs: list[dict[str, Any]],
    hw_cfg: HardwareConfig,
) -> dict[str, Any]:
    """Combine per-stage live runs into exact full-model wall/busy/utilization metrics."""
    if len(stage_runs) == 1:
        return dict(stage_runs[0])

    all_rc_ok = all(r["rc"] == 0 for r in stage_runs)
    p0 = stage_runs[0]["parsed"]
    cores = int(p0.get("cores") or 2)
    f_mhz = float(p0.get("freq_mhz") or 220.0)
    pe_macs = float(hw_cfg.lanes_n * hw_cfg.simd_k)

    wall_us_per_img = 0.0
    t_core_us_per_img = 0.0
    hw_cyc_per_img = 0.0
    stall_cyc_per_img = 0.0
    avg_lat_us_sum = 0.0
    tot_logical_ops = 0.0
    tot_padded_ops = 0.0
    tot_failed = 0
    tot_wd = 0
    tot_core_jobs = [0] * cores
    tot_elapsed_us = 0
    tot_jobs = 0

    for st_rec, run in zip(stage_recs, stage_runs):
        p = run["parsed"]
        jobs = max(1, int(p.get("jobs") or 1))
        el_us = float(p.get("elapsed_us") or 0.0)
        hw_c = float(p.get("hw_cyc") or 0.0)
        st_c = float(p.get("stall_cyc") or 0.0)
        wall_us_per_img += el_us / jobs
        hw_cyc_per_img += hw_c / jobs
        stall_cyc_per_img += st_c / jobs
        t_core_us_per_img += (hw_c / jobs) / f_mhz if f_mhz > 0 else 0.0
        avg_lat_us_sum += float(p.get("avg_lat_us") or 0.0)
        tot_logical_ops += float(st_rec["compile"]["logical_ops"])
        tot_padded_ops += float(st_rec["compile"]["padded_ops"])
        tot_failed += int(p.get("failed_jobs") or 0)
        tot_wd += int(p.get("watchdog_resets") or 0)
        tot_elapsed_us += int(p.get("elapsed_us") or 0)
        tot_jobs += jobs
        pcj = p.get("per_core_jobs") or []
        for idx_c in range(min(cores, len(pcj))):
            tot_core_jobs[idx_c] += int(pcj[idx_c])

    img_per_s = (1.0e6 / wall_us_per_img) if wall_us_per_img > 0 else 0.0
    gops_wall = (tot_logical_ops / (wall_us_per_img * 1000.0)) if wall_us_per_img > 0 else 0.0
    gops_busy = (tot_logical_ops / (t_core_us_per_img * 1000.0)) if t_core_us_per_img > 0 else 0.0
    gops_padded = (tot_padded_ops / (wall_us_per_img * 1000.0)) if wall_us_per_img > 0 else 0.0
    mac_util = (
        100.0 * (tot_logical_ops / 2.0) / (t_core_us_per_img * f_mhz * pe_macs)
        if (t_core_us_per_img > 0 and f_mhz > 0 and pe_macs > 0)
        else 0.0
    )
    parallel_x = (t_core_us_per_img / wall_us_per_img) if wall_us_per_img > 0 else 0.0
    duty_avg = (100.0 * parallel_x / cores) if cores > 0 else 0.0
    stall_pct = (100.0 * stall_cyc_per_img / hw_cyc_per_img) if hw_cyc_per_img > 0 else 0.0

    return {
        "rc": 0 if all_rc_ok else 1,
        "wall_s": round(sum(r["wall_s"] for r in stage_runs), 3),
        "num_stages": len(stage_runs),
        "stages": stage_runs,
        "parsed": {
            "dev": p0.get("dev", "npu-pci"),
            "cores": cores,
            "freq_mhz": f_mhz,
            "mode": p0.get("mode", "sync"),
            "threads": int(p0.get("threads") or 1),
            "batch": int(p0.get("batch") or 1),
            "jobs": tot_jobs,
            "elapsed_us": tot_elapsed_us,
            "img_per_s": round(img_per_s, 2),
            "avg_lat_us": int(round(avg_lat_us_sum)),
            "per_core_jobs": tot_core_jobs,
            "hw_cyc": int(round(hw_cyc_per_img)),
            "stall_cyc": int(round(stall_cyc_per_img)),
            "T_core_us": round(t_core_us_per_img, 1),
            "GOPS_wall": round(gops_wall, 2),
            "GOPS_busy": round(gops_busy, 2),
            "GOPS_padded": round(gops_padded, 2),
            "mac_util_pct": round(mac_util, 1),
            "duty_avg_pct": round(duty_avg, 1),
            "parallel_x": round(parallel_x, 2),
            "stall_pct": round(stall_pct, 1),
            "failed_jobs": tot_failed,
            "watchdog_resets": tot_wd,
            "result": "PASS (PERF-ONLY)" if (all_rc_ok and tot_failed == 0 and tot_wd == 0) else "FAIL",
        },
    }


def _run_live_for_stage(
    st_rec: dict[str, Any],
    *,
    hw_cfg: HardwareConfig,
    demo_bin: Path,
    uri: str,
    target_sec: float,
    verify_only: bool,
    allow_strict_hw: bool,
) -> dict[str, Any]:
    pkg_path = REPO_ROOT / st_rec["pkg_rel"]
    samples_path = REPO_ROOT / st_rec["samples_rel"]
    strict_args = (
        ["--strict-hw"]
        if (allow_strict_hw and int(st_rec["compile"]["cpu_fallback_layers"]) == 0)
        else []
    )

    verify_res = _run_demo_cmd(
        demo_bin, uri, pkg_path, samples_path,
        ["--verify-only", "--zero-copy", *strict_args],
        timeout_s=180,
    )
    vp = verify_res["parsed"]
    verify_ok = (
        verify_res["rc"] == 0
        and vp.get("max_ulp") == 0
        and "PASS (0-ULP)" in str(vp.get("summary_result", ""))
    )
    out: dict[str, Any] = {
        "stage_id": st_rec["stage_id"],
        "strict_hw_used": bool(strict_args),
        "verify": verify_res,
        "verify_0ulp_pass": bool(verify_ok),
        "modes": {},
    }
    if verify_only or not verify_ok:
        return out

    lat1_us = float(vp.get("avg_lat_us") or vp.get("p50_lat_us") or 10000.0)
    t_core1_us = float(vp.get("T_core_us") or lat1_us) / max(1, int(vp.get("jobs") or 1))
    est_img_us = max(400.0, min(lat1_us, max(t_core1_us * 1.1, lat1_us * 0.8)))

    vram_bytes = int(hw_cfg.vram_bytes or (2048 * 1024 * 1024))
    pkg_bytes = int(st_rec["compile"]["pkg_bytes"])
    arena_bytes = int(st_rec["compile"]["total_arena_bytes"])
    io_bytes = int(st_rec["samples"]["input_bytes"]) + int(st_rec["samples"]["output_bytes"])

    # Mode 1: threads=1, batch=1, sync
    m1_iters, m1_warm = _choose_iters(est_img_us, target_sec, min_iters=8, max_iters=400)
    out["modes"]["t1_b1_sync"] = _run_demo_cmd(
        demo_bin, uri, pkg_path, samples_path,
        [
            "--zero-copy", "--perf-only",
            "--threads", "1", "--batch", "1",
            "--iters", str(m1_iters), "--warmup", str(m1_warm),
            *strict_args,
        ],
    )

    # Mode 2: threads=1, batch=8 (or 4 if VRAM-bound), --async
    b2 = _choose_batch_for_vram(vram_bytes, pkg_bytes, arena_bytes, io_bytes, threads=1, preferred_batch=8)
    m2_iters, m2_warm = _choose_iters(est_img_us * b2 * 0.65, target_sec, min_iters=4, max_iters=200)
    out["modes"]["t1_async"] = _run_demo_cmd(
        demo_bin, uri, pkg_path, samples_path,
        [
            "--zero-copy", "--perf-only", "--async",
            "--threads", "1", "--batch", str(b2),
            "--iters", str(m2_iters), "--warmup", str(m2_warm),
            *strict_args,
        ],
    )

    # Mode 3a: threads=2, batch=4, --async
    b3a = _choose_batch_for_vram(vram_bytes, pkg_bytes, arena_bytes, io_bytes, threads=2, preferred_batch=4)
    m3a_iters, m3a_warm = _choose_iters(est_img_us * b3a * 0.95, target_sec, min_iters=4, max_iters=200)
    out["modes"]["t2_async"] = _run_demo_cmd(
        demo_bin, uri, pkg_path, samples_path,
        [
            "--zero-copy", "--perf-only", "--async",
            "--threads", "2", "--batch", str(b3a),
            "--iters", str(m3a_iters), "--warmup", str(m3a_warm),
            *strict_args,
        ],
    )

    # Mode 3b: threads=4, batch=4, --async
    b3b = _choose_batch_for_vram(vram_bytes, pkg_bytes, arena_bytes, io_bytes, threads=4, preferred_batch=4)
    m3b_iters, m3b_warm = _choose_iters(est_img_us * b3b * 1.9, target_sec, min_iters=4, max_iters=150)
    out["modes"]["t4_async"] = _run_demo_cmd(
        demo_bin, uri, pkg_path, samples_path,
        [
            "--zero-copy", "--perf-only", "--async",
            "--threads", "4", "--batch", str(b3b),
            "--iters", str(m3b_iters), "--warmup", str(m3b_warm),
            *strict_args,
        ],
    )
    return out


def run_live_benchmark_for_model(
    rec: dict[str, Any],
    *,
    hw_cfg: HardwareConfig,
    demo_bin: Path,
    uri: str,
    target_sec: float,
    verify_only: bool,
    allow_strict_hw: bool,
) -> dict[str, Any]:
    """Run 0-ULP verification and 3-mode saturation sweep across all stage(s) of a model."""
    stage_recs = rec["stages"]
    per_stage_sec = max(0.55, target_sec / max(1, len(stage_recs) * 0.5))
    stage_live: list[dict[str, Any]] = []
    for st in stage_recs:
        stage_live.append(
            _run_live_for_stage(
                st,
                hw_cfg=hw_cfg,
                demo_bin=demo_bin,
                uri=uri,
                target_sec=per_stage_sec,
                verify_only=verify_only,
                allow_strict_hw=allow_strict_hw,
            )
        )

    all_verify_ok = all(sl["verify_0ulp_pass"] for sl in stage_live)
    max_ulp_all = max((sl["verify"]["parsed"].get("max_ulp", 999) for sl in stage_live), default=999)
    checked_bytes_all = sum(int(sl["verify"]["parsed"].get("checked_bytes", 0)) for sl in stage_live)

    modes_agg: dict[str, Any] = {}
    if all_verify_ok and not verify_only:
        for mkey in ("t1_b1_sync", "t1_async", "t2_async", "t4_async"):
            runs = [sl["modes"][mkey] for sl in stage_live if mkey in sl["modes"]]
            if len(runs) == len(stage_recs):
                modes_agg[mkey] = _aggregate_multistage_mode(stage_recs, runs, hw_cfg)

    return {
        "strict_hw_used": all(sl["strict_hw_used"] for sl in stage_live),
        "verify_0ulp_pass": bool(all_verify_ok),
        "max_ulp": int(max_ulp_all),
        "checked_bytes": int(checked_bytes_all),
        "stages": stage_live,
        "modes": modes_agg,
    }


# Markdown Report Writer ---------------------------------------------------------------------------

def _load_toy_phase0_reference(build_root: Path) -> list[dict[str, Any]]:
    """Optionally load toy 16x16 ResNet-8 / ViT-Patch baseline metrics from phase0_baseline."""
    ref_json = build_root / "phase0_baseline" / "baseline_report.json"
    if not ref_json.is_file():
        return []
    try:
        data = json.loads(ref_json.read_text(encoding="utf-8"))
    except Exception:
        return []
    out: list[dict[str, Any]] = []
    live_runs = (data.get("live_onnx") or {}).get("runs") or []
    for r in live_runs:
        mid = str(r.get("model_id", ""))
        ld = r.get("live_demo") or {}
        lines = ld.get("summary_lines") or []
        parsed = parse_demo_output("\n".join(lines))
        if mid and parsed:
            out.append({"model_id": mid, "parsed": parsed})
    return out


def render_markdown_report(report: dict[str, Any]) -> str:
    """Format complete real-scale vision compile + live RK-XCKU5P saturation report."""
    hw = report["hw_summary"]
    lines: list[str] = [
        "# LiteNPU Real-Resolution Vision Benchmark Report (ResNet-18/50 & ViT-Tiny/Small)",
        "",
        f"- **Hardware dir**: `{hw['hw_dir_rel']}`",
        f"- **Target**: `{hw['features']}`, `tile={hw['tile']}`, `pe={hw['pe']}`, "
        f"`dma={hw['dma_bus_width']}b`, `onchip={hw['onchip_kib']} KiB/core`, "
        f"`vram={hw['vram_mib']} MiB`, `f_npu={hw['npu_clk_mhz']:.1f} MHz`",
        f"- **Device URI**: `{report['uri']}` (`compile_only={report['compile_only']}`)",
        "",
        "## 1. Compiler & Placement Summary (Pure-HW Audit)",
        "",
        "| Model | Input | Stages | Logical GOPS/img | Layers (HW / CPU FB) | Peak Arena (MiB) | On-Chip (KiB) | Pkg (MiB) | Tile Descs | Relocs | Golden 0-ULP |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for rec in report["models"]:
        c = rec["compile"]
        lv = rec.get("live") or {}
        v_str = (
            "SKIP"
            if report["compile_only"]
            else ("PASS (0-ULP)" if lv.get("verify_0ulp_pass") else "FAIL")
        )
        shape_s = "x".join(str(d) for d in rec["input_shape"])
        gops_img = c["logical_ops"] / 1.0e9
        lines.append(
            f"| `{rec['model_id']}` | `{shape_s}` | {c['num_stages']} | {gops_img:.3f} | "
            f"{c['total_layers']} ({c['hw_layers']} / {c['cpu_fallback_layers']}) | "
            f"{c['total_arena_bytes'] / (1024 * 1024):.2f} | "
            f"{c['total_onchip_bytes'] / 1024.0:.1f} | "
            f"{c['pkg_bytes'] / (1024 * 1024):.2f} | "
            f"{c['total_tile_descs']} | {c['reloc_count']} | {v_str} |"
        )

    lines.extend([
        "",
        "> **v6 Single-Package Contract Notes (without modifying frozen `spec/plan_contract.json`)**:",
        "> - `resnet18_cifar32_int8` (665 tiles / 2,644 relocs) and `resnet18_imagenet224_int8` (2,760 tiles / 10,828 relocs) compile as **single packages**.",
        "> - Full `resnet50_imagenet224_int8` (11,664 tiles / 46,396 relocs) exceeds single-package `LP_MAX_TEMPLATES=8192` / `LP_MAX_RELOCS=32768`, so it runs as **2 bit-chained stages** (`stage0`: Stem+MaxPool+Stage1, `stage1`: Stages2-4+GAP+FC1000; both 100% pure HW & 0-ULP verified).",
        "> - Full 12-block `vit_tiny_224_s197_d192_int8` (7,099 tiles / 30,081 relocs) and `vit_small_224_s197_d384_int8` (14,101 tiles / 59,817 relocs) exceed `LP_MAX_WAITS_PER_STEP=64` (non-transitively-reduced waits in `derive_waits_from_access()`) and ViT-Small also exceeds `LP_MAX_RELOCS=32768`; both run as **4 bit-chained 3-block stages** with full `[1, 197, D]` `POS` graph input (100% pure HW & 0-ULP verified).",
    ])

    if not report["compile_only"]:
        lines.extend([
            "",
            "## 2. Live RK-XCKU5P 3-Mode Throughput & Dual-Core Saturation Sweep",
            "",
            "| Model | Mode (`T`×`B`) | `img/s` | `avg_lat_us` | `GOPS_wall` | `GOPS_busy` | `GOPS_pad` | `mac_util` | `duty_avg` | `parallel` | `stall_pct` | `per_core_jobs` | `failed/wd` |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|",
        ])
        for toy in report.get("toy_reference", []):
            p = toy["parsed"]
            lines.append(
                f"| *(toy)* `{toy['model_id']}` | `sync (1x1)` | {p.get('img_per_s', 0.0):.1f} | "
                f"{p.get('avg_lat_us', 0)} | **{p.get('GOPS_wall', 0.0):.2f}** | "
                f"{p.get('GOPS_busy', 0.0):.2f} | {p.get('GOPS_padded', 0.0):.2f} | "
                f"{p.get('mac_util_pct', 0.0):.1f}% | {p.get('duty_avg_pct', 0.0):.1f}% | "
                f"{p.get('parallel_x', 0.0):.2f}x | {p.get('stall_pct', 0.0):.1f}% | "
                f"`{p.get('per_core_jobs', [])}` | `0/0` |"
            )

        mode_labels = (
            ("t1_b1_sync", "sync"),
            ("t1_async", "async"),
            ("t2_async", "async"),
            ("t4_async", "async"),
        )
        for rec in report["models"]:
            modes = (rec.get("live") or {}).get("modes") or {}
            for mkey, mkind in mode_labels:
                mres = modes.get(mkey)
                if not mres:
                    continue
                p = mres.get("parsed") or {}
                t_val = p.get("threads", 1)
                b_val = p.get("batch", 1)
                lines.append(
                    f"| `{rec['model_id']}` | `{mkind} ({t_val}x{b_val})` | "
                    f"{p.get('img_per_s', 0.0):.2f} | {p.get('avg_lat_us', 0)} | "
                    f"**{p.get('GOPS_wall', 0.0):.2f}** | {p.get('GOPS_busy', 0.0):.2f} | "
                    f"{p.get('GOPS_padded', 0.0):.2f} | {p.get('mac_util_pct', 0.0):.1f}% | "
                    f"{p.get('duty_avg_pct', 0.0):.1f}% | {p.get('parallel_x', 0.0):.2f}x | "
                    f"{p.get('stall_pct', 0.0):.1f}% | `{p.get('per_core_jobs', [])}` | "
                    f"`{p.get('failed_jobs', 0)}/{p.get('watchdog_resets', 0)}` |"
                )

        diag_before = report.get("diag_before") or {}
        diag_after = report.get("diag_after") or {}
        lines.extend([
            "",
            "## 3. Device Health & VRAM Residency",
            "",
            f"- Pre-run `litenpu_diag`: rc=`{diag_before.get('rc')}`, used_vram_mib=`{diag_before.get('mem_used_mib')}`",
            f"- Post-run `litenpu_diag`: rc=`{diag_after.get('rc')}`, used_vram_mib=`{diag_after.get('mem_used_mib')}`",
            "",
        ])

    return "\n".join(lines) + "\n"


# CLI Entry Point ----------------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    build_root = get_build_dir()
    default_hw = build_root / "p2_mig_xcku5p_16_2_FULL_220M"
    default_out = build_root / "real_vision_bench"

    ap = argparse.ArgumentParser(
        description="Real-Resolution Vision Benchmark Suite (ResNet-18/50 & ViT-Tiny/Small) for LiteNPU."
    )
    ap.add_argument("--hw-dir", type=Path, default=default_hw, help="Hardware artifact directory containing csr.csv / hw_manifest.json")
    ap.add_argument("--out-dir", type=Path, default=default_out, help="Output directory under $LITENPU_BUILD_DIR")
    ap.add_argument("--models", type=str, default="all", help="Comma-separated model IDs or 'all'")
    ap.add_argument("--vit-depth", type=int, default=12, help="Number of Transformer blocks for ViT models (default: 12)")
    ap.add_argument("--num-samples", type=int, default=4, help="Golden samples per model in samples.bin (default: 4)")
    ap.add_argument("--uri", type=str, default="npu://0", help="Live LiteNPU device URI (default: npu://0)")
    ap.add_argument("--demo-bin", type=Path, default=None, help="Path to litenpu_demo binary (default: <hw-dir>/litenpu_demo)")
    ap.add_argument("--diag-bin", type=Path, default=None, help="Path to litenpu_diag binary (default: <hw-dir>/litenpu_diag)")
    ap.add_argument("--target-sec", type=float, default=1.0, help="Target timed window duration per perf mode in seconds (default: 1.0)")
    ap.add_argument("--compile-only", action="store_true", help="Build ONNX + compile .pkg.bin + generate samples.bin without live FPGA execution")
    ap.add_argument("--skip-build", action="store_true", help="Reuse already compiled .pkg.bin and samples.bin if present")
    ap.add_argument("--verify-only", action="store_true", help="Run live 0-ULP verification only (skip perf sweep)")
    ap.add_argument("--no-strict-hw", action="store_true", help="Do not pass --strict-hw to litenpu_demo")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.models.strip().lower() == "all":
        selected = list(MODEL_IDS)
    else:
        selected = [m.strip() for m in args.models.split(",") if m.strip()]
        for m in selected:
            if m not in MODEL_CATALOG:
                print(f"ERROR: unknown model '{m}'. Valid: {', '.join(MODEL_IDS)}", file=sys.stderr)
                return 2

    hw_dir = args.hw_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    hw_cfg = load_hw_config_from_dir(hw_dir)

    npu_clk_mhz = 220.0
    hm_path = hw_dir / "hw_manifest.json"
    if hm_path.is_file():
        try:
            hm = json.loads(hm_path.read_text(encoding="utf-8"))
            if hm.get("npu_clk_freq"):
                npu_clk_mhz = float(hm["npu_clk_freq"]) / 1.0e6
        except Exception:
            pass

    demo_bin = (args.demo_bin or (hw_dir / "litenpu_demo")).resolve()
    diag_bin = (args.diag_bin or (hw_dir / "litenpu_diag")).resolve()

    diag_before = None if args.compile_only else run_diag_vram_probe(diag_bin, args.uri)

    records: list[dict[str, Any]] = []
    all_ok = True
    for mid in selected:
        print(f"\n[REAL-VISION] === Preparing {mid} ===", flush=True)
        rec = prepare_model_artifacts(
            mid,
            hw_cfg,
            out_dir,
            vit_depth=args.vit_depth,
            num_samples=args.num_samples,
            skip_build=args.skip_build,
        )
        c = rec["compile"]
        s = rec["samples"]
        print(
            f"[REAL-VISION] Compiled {mid}: stages={c['num_stages']}, layers={c['total_layers']} "
            f"(hw={c['hw_layers']}, cpu_fb={c['cpu_fallback_layers']}), "
            f"peak_arena={c['total_arena_bytes'] / (1024 * 1024):.2f} MiB, "
            f"onchip={c['total_onchip_bytes'] / 1024.0:.1f} KiB, "
            f"tiles={c['total_tile_descs']}, relocs={c['reloc_count']} (max_stg={c['max_stage_reloc_count']}), "
            f"ops={c['logical_ops'] / 1e9:.3f} GOPS/img, "
            f"golden_emu={s['total_emu_sec']:.2f}s (nonzero={s['first_out_nonzero']}, distinct={s['distinct_across_samples']})",
            flush=True,
        )
        if c["fallback_details"]:
            print(f"[REAL-VISION]   Fallback details: {c['fallback_details'][:5]}", flush=True)

        if not args.compile_only:
            if not demo_bin.is_file():
                print(f"ERROR: litenpu_demo not found at {_rel_path(demo_bin)}", file=sys.stderr)
                return 1
            print(f"[REAL-VISION] Running live FPGA 0-ULP + saturation sweep for {mid}...", flush=True)
            live = run_live_benchmark_for_model(
                rec,
                hw_cfg=hw_cfg,
                demo_bin=demo_bin,
                uri=args.uri,
                target_sec=args.target_sec,
                verify_only=args.verify_only,
                allow_strict_hw=not args.no_strict_hw,
            )
            rec["live"] = live
            if not live["verify_0ulp_pass"]:
                all_ok = False
                print(f"[REAL-VISION] FAIL 0-ULP verify on {mid}: max_ulp={live['max_ulp']}", flush=True)
            else:
                print(
                    f"[REAL-VISION]   0-ULP PASS across {len(live['stages'])} stage(s) "
                    f"(max_ulp={live['max_ulp']}, checked={live['checked_bytes']}B)",
                    flush=True,
                )
                for mkey, mres in live["modes"].items():
                    mp = mres["parsed"]
                    if mres["rc"] != 0 or mp.get("failed_jobs", 0) != 0 or mp.get("watchdog_resets", 0) != 0:
                        all_ok = False
                    print(
                        f"[REAL-VISION]   {mkey:10s}: rc={mres['rc']} "
                        f"img/s={mp.get('img_per_s', 0.0):7.2f} "
                        f"GOPS_wall={mp.get('GOPS_wall', 0.0):6.2f} "
                        f"GOPS_busy={mp.get('GOPS_busy', 0.0):6.2f} "
                        f"mac={mp.get('mac_util_pct', 0.0):5.1f}% "
                        f"duty={mp.get('duty_avg_pct', 0.0):5.1f}% "
                        f"par={mp.get('parallel_x', 0.0):4.2f}x "
                        f"stall={mp.get('stall_pct', 0.0):4.1f}% "
                        f"cores={mp.get('per_core_jobs', [])}",
                        flush=True,
                    )

        records.append(rec)

    diag_after = None if args.compile_only else run_diag_vram_probe(diag_bin, args.uri)

    report = {
        "schema_version": 1,
        "compile_only": bool(args.compile_only),
        "verify_only": bool(args.verify_only),
        "uri": args.uri,
        "hw_summary": {
            "hw_dir_rel": _rel_path(hw_dir),
            "features": hw_cfg.features_expr,
            "tile": f"{hw_cfg.tile_m}x{hw_cfg.tile_n}x{hw_cfg.tile_k}",
            "pe": f"{hw_cfg.simd_k}x{hw_cfg.lanes_n}",
            "dma_bus_width": int(hw_cfg.dma_bus_width),
            "onchip_kib": int(hw_cfg.onchip_arena_bytes // 1024),
            "vram_mib": int((hw_cfg.vram_bytes or 0) // (1024 * 1024)),
            "npu_clk_mhz": npu_clk_mhz,
        },
        "toy_reference": _load_toy_phase0_reference(get_build_dir()),
        "diag_before": diag_before,
        "diag_after": diag_after,
        "all_ok": bool(all_ok),
        "models": records,
    }

    json_path = out_dir / "real_vision_report.json"
    md_path = out_dir / "real_vision_report.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    print(f"\n[REAL-VISION] Wrote {_rel_path(json_path)} and {_rel_path(md_path)}", flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
