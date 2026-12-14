#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Compact, architecture-faithful ONNX QDQ proxies for the feature-compatibility matrix.

Each builder emits a *small* graph that keeps the operator/feature profile of a well-known
model family while scaling spatial resolution, channel counts and depth down far enough that
the model can be compiled and simulated (`migen_sim` / Vivado `xsim`) in seconds.  They are
deliberately built from the public :class:`test.harness.models.OnnxQDQGraphBuilder` so that the
matrix suite stays a consumer of the reusable harness rather than a fork of it.

The proxies are *not* numerically equivalent to the reference checkpoints: they carry random
(but deterministically seeded) QDQ weights.  What is verified is that the graph structure,
operator mix and minimum `HWFeature` mask of the family compile, run on the tile engine without
feature-gated CPU fallback, and produce byte-identical results in all software/RTL tiers.
"""

from __future__ import annotations

import numpy as np
import onnx
from onnx import TensorProto, helper

from litenpu.common import DType
from test.harness.models import (
    OnnxQDQGraphBuilder,
    build_parametric_causal_decoder_onnx,
    build_parametric_embedding_gather_onnx,
    build_parametric_gemm_onnx,
    build_parametric_resnet_onnx,
    build_parametric_transformer_onnx,
    build_parametric_unet_yolo_sppf_onnx,
    build_parametric_vit_onnx,
)


# Small Graph Primitives ---------------------------------------------------------------------------

def _maxpool(b: OnnxQDQGraphBuilder, src: str, prefix: str, k: int = 2, s: int = 2,
             pad: int = 0, scale: float = 0.032) -> str:
    raw = f"{prefix}_raw"
    b.nodes.append(helper.make_node(
        "MaxPool", [src], [raw],
        kernel_shape=[k, k], strides=[s, s], pads=[pad, pad, pad, pad], name=prefix,
    ))
    return b.qdq(raw, prefix, scale)


def _avgpool(b: OnnxQDQGraphBuilder, src: str, prefix: str, k: int = 2, s: int = 2,
             pad: int = 0, scale: float = 0.032) -> str:
    raw = f"{prefix}_raw"
    b.nodes.append(helper.make_node(
        "AveragePool", [src], [raw],
        kernel_shape=[k, k], strides=[s, s], pads=[pad, pad, pad, pad],
        count_include_pad=0, name=prefix,
    ))
    return b.qdq(raw, prefix, scale)


def _gap(b: OnnxQDQGraphBuilder, src: str, prefix: str, scale: float = 0.032) -> str:
    raw = f"{prefix}_raw"
    b.nodes.append(helper.make_node("GlobalAveragePool", [src], [raw], name=prefix))
    return b.qdq(raw, prefix, scale)


def _flatten(b: OnnxQDQGraphBuilder, src: str, prefix: str) -> str:
    out = f"{prefix}_flat"
    b.nodes.append(helper.make_node("Flatten", [src], [out], axis=1, name=prefix))
    return out


def _add(b: OnnxQDQGraphBuilder, lhs: str, rhs: str, prefix: str, scale: float = 0.035) -> str:
    raw = f"{prefix}_raw"
    b.nodes.append(helper.make_node("Add", [lhs, rhs], [raw], name=prefix))
    return b.qdq(raw, prefix, scale)


def _mul(b: OnnxQDQGraphBuilder, lhs: str, rhs: str, prefix: str, scale: float = 0.035) -> str:
    raw = f"{prefix}_raw"
    b.nodes.append(helper.make_node("Mul", [lhs, rhs], [raw], name=prefix))
    return b.qdq(raw, prefix, scale)


def _concat(b: OnnxQDQGraphBuilder, srcs: list[str], prefix: str, axis: int = 1,
            scale: float = 0.035) -> str:
    raw = f"{prefix}_raw"
    b.nodes.append(helper.make_node("Concat", srcs, [raw], axis=axis, name=prefix))
    return b.qdq(raw, prefix, scale)


def _slice(b: OnnxQDQGraphBuilder, src: str, prefix: str, start: int, end: int,
           axis: int = 1, step: int = 1, scale: float = 0.032) -> str:
    raw = f"{prefix}_raw"
    b.nodes.append(helper.make_node(
        "Slice",
        [src, b.const(f"{prefix}_s", [start]), b.const(f"{prefix}_e", [end]),
         b.const(f"{prefix}_a", [axis]), b.const(f"{prefix}_st", [step])],
        [raw], name=prefix,
    ))
    return b.qdq(raw, prefix, scale)


def _resize_nearest(b: OnnxQDQGraphBuilder, src: str, prefix: str, sh: int = 2,
                    sw: int = 2, scale: float = 0.035) -> str:
    roi = b.const(f"{prefix}_roi", np.array([], dtype=np.float32))
    sc  = b.const(f"{prefix}_sc", np.array([1.0, 1.0, float(sh), float(sw)], dtype=np.float32))
    raw = f"{prefix}_raw"
    b.nodes.append(helper.make_node("Resize", [src, roi, sc], [raw], mode="nearest", name=prefix))
    return b.qdq(raw, prefix, scale)


def _se_block(b: OnnxQDQGraphBuilder, rng: np.random.Generator, src: str, prefix: str,
              channels: int, scale: float = 0.035) -> str:
    """Squeeze-and-excitation: GAP -> 1x1 -> Relu -> 1x1 -> Sigmoid -> broadcast Mul."""
    gap = _gap(b, src, f"{prefix}_gap", scale)
    se1 = b.conv2d(rng, gap, f"{prefix}_fc1", channels, max(4, channels // 4),
                   kh=1, kw=1, pad=0, act="relu", out_scale=scale)
    se2 = b.conv2d(rng, se1, f"{prefix}_fc2", max(4, channels // 4), channels,
                   kh=1, kw=1, pad=0, act="sigmoid", out_scale=(1.0 / 256.0))
    return _mul(b, src, se2, f"{prefix}_mul", scale)


def _dw_block(b: OnnxQDQGraphBuilder, rng: np.random.Generator, src: str, prefix: str,
              channels: int, stride: int = 1, act: str | None = "relu",
              scale: float = 0.035) -> str:
    return b.conv2d(rng, src, prefix, channels, channels, kh=3, kw=3, stride=stride,
                    pad=1, groups=channels, act=act, out_scale=scale)


def _inverted_residual(b: OnnxQDQGraphBuilder, rng: np.random.Generator, src: str, prefix: str,
                       c_in: int, c_mid: int, c_out: int, stride: int = 1,
                       act: str = "relu", se: bool = False, residual: bool = True,
                       scale: float = 0.035) -> str:
    """MobileNetV2/V3/EfficientNet-style MBConv block."""
    e = b.conv2d(rng, src, f"{prefix}_exp", c_in, c_mid, kh=1, kw=1, pad=0,
                 act=act, out_scale=scale)
    d = _dw_block(b, rng, e, f"{prefix}_dw", c_mid, stride=stride, act=act, scale=scale)
    if se:
        d = _se_block(b, rng, d, f"{prefix}_se", c_mid, scale)
    p = b.conv2d(rng, d, f"{prefix}_prj", c_mid, c_out, kh=1, kw=1, pad=0,
                 act=None, out_scale=scale)
    if residual and stride == 1 and c_in == c_out:
        return _add(b, src, p, f"{prefix}_res", scale)
    return p


def _nchw_tokens(b: OnnxQDQGraphBuilder, src: str, prefix: str) -> str:
    """`(1, C, H, W)` -> `(1, H*W, C)` tokens using the same alias chain as the ViT builder."""
    flat = f"{prefix}_flat"
    tr   = f"{prefix}_tr"
    tok  = f"{prefix}_tok"
    b.nodes.extend([
        helper.make_node("Flatten", [src], [flat], axis=2, name=f"{prefix}_flat"),
        helper.make_node("Transpose", [flat], [tr], perm=[1, 0], name=f"{prefix}_tr"),
        helper.make_node(
            "Unsqueeze", [tr, b.const(f"{prefix}_us", np.array([0], dtype=np.int64))],
            [tok], name=f"{prefix}_us",
        ),
    ])
    return tok


def _classifier_head(b: OnnxQDQGraphBuilder, rng: np.random.Generator, src: str, prefix: str,
                     channels: int, classes: int, scale: float = 0.035) -> str:
    gap = _gap(b, src, f"{prefix}_gap", scale)
    flat = _flatten(b, gap, f"{prefix}_flat")
    return b.linear(rng, flat, f"{prefix}_fc", channels, classes, use_gemm_transb=True)


def _vit_block(b: OnnxQDQGraphBuilder, rng: np.random.Generator, src: str, prefix: str,
               seq_len: int, d_model: int, num_heads: int, ffn_dim: int,
               scale: float = 0.04) -> str:
    """Pre-LN Transformer encoder block (LayerNorm + MHSA + GELU FFN + residuals)."""
    ln1  = b.layernorm(rng, src, f"{prefix}_ln1", d_model, out_scale=scale)
    attn = b.mhsa_block(rng, ln1, f"{prefix}_mhsa", seq_len, d_model, num_heads)
    r1   = _add(b, src, attn, f"{prefix}_res1", scale)
    ln2  = b.layernorm(rng, r1, f"{prefix}_ln2", d_model, out_scale=scale)
    fc1  = b.linear(rng, ln2, f"{prefix}_fc1", d_model, ffn_dim, act="gelu", out_scale=scale)
    fc2  = b.linear(rng, fc1, f"{prefix}_fc2", ffn_dim, d_model, act=None, out_scale=scale)
    return _add(b, r1, fc2, f"{prefix}_res2", scale)


# CORE_BASE / POINTWISE ----------------------------------------------------------------------------

def build_dlinear_mlp(*, seed: int = 2001) -> onnx.ModelProto:
    """DLinear / N-BEATS style pure Linear/MLP forecaster proxy (`CORE_BASE`)."""
    return build_parametric_gemm_onnx(
        m_rows=16, k_cols=64, n_cols=32, hidden_dim=64, act="relu", seed=seed,
    )


def build_dlrm_recommender(*, seed: int = 2002) -> onnx.ModelProto:
    """DLRM / Wide&Deep proxy: Embedding Gather + PosAdd + MLP (`POINTWISE` + core GEMM)."""
    return build_parametric_embedding_gather_onnx(
        vocab_size=64, seq_len=7, emb_dim=96, out_dim=24, seed=seed,
    )


# SPATIAL2D ----------------------------------------------------------------------------------------

def build_lenet5(*, seed: int = 2101) -> onnx.ModelProto:
    """LeNet-5 / MNIST-8 proxy: Conv(ReLU) + MaxPool + Conv(ReLU) + MaxPool + FC (`SPATIAL2D`)."""
    rng = np.random.default_rng(seed)
    b   = OnnxQDQGraphBuilder("lenet5_mnist", act_dtype=DType.INT8)
    x   = b.qdq("X", "in", 0.02, 0)
    c1  = b.conv2d(rng, x, "c1", 1, 6, kh=5, kw=5, pad=2, act="relu")
    p1  = _maxpool(b, c1, "p1")
    c2  = b.conv2d(rng, p1, "c2", 6, 16, kh=5, kw=5, pad=0, act="relu")
    p2  = _maxpool(b, c2, "p2")
    out = _classifier_head(b, rng, p2, "head", 16, 10)
    return b.finalize("X", (1, 1, 16, 16), out, (1, 10))


def build_mobilenetv1(*, seed: int = 2102) -> onnx.ModelProto:
    """MobileNetV1 proxy: stem Conv + Depthwise/Pointwise stack + GAP (`SPATIAL2D`, no residual)."""
    rng = np.random.default_rng(seed)
    b   = OnnxQDQGraphBuilder("mobilenet_v1", act_dtype=DType.INT8)
    x   = b.qdq("X", "in", 0.02, 0)
    c   = b.conv2d(rng, x, "stem", 3, 16, kh=3, kw=3, stride=2, pad=1, act="relu")
    c_in = 16
    for idx, (c_out, stride) in enumerate(((32, 1), (64, 2), (96, 2))):
        d = _dw_block(b, rng, c, f"dw{idx}", c_in, stride=stride, act="relu")
        c = b.conv2d(rng, d, f"pw{idx}", c_in, c_out, kh=1, kw=1, pad=0, act="relu")
        c_in = c_out
    out = _classifier_head(b, rng, c, "head", c_in, 10)
    return b.finalize("X", (1, 3, 32, 32), out, (1, 10))


def build_ds_cnn_kws(*, seed: int = 2103) -> onnx.ModelProto:
    """DS-CNN keyword-spotting proxy: Conv + DW/PW + Pool + FC (`SPATIAL2D`)."""
    rng = np.random.default_rng(seed)
    b   = OnnxQDQGraphBuilder("ds_cnn_kws", act_dtype=DType.INT8)
    x   = b.qdq("X", "in", 0.02, 0)
    c   = b.conv2d(rng, x, "c0", 1, 16, kh=3, kw=3, pad=1, act="relu")
    c   = _dw_block(b, rng, c, "dw0", 16)
    c   = b.conv2d(rng, c, "pw0", 16, 24, kh=1, kw=1, pad=0, act="relu")
    c   = _maxpool(b, c, "mp0")
    c   = _dw_block(b, rng, c, "dw1", 24)
    c   = b.conv2d(rng, c, "pw1", 24, 32, kh=1, kw=1, pad=0, act="relu")
    c   = _maxpool(b, c, "mp1")
    out = _classifier_head(b, rng, c, "head", 32, 12)
    return b.finalize("X", (1, 1, 32, 32), out, (1, 12))


def build_vgg16(*, seed: int = 2104) -> onnx.ModelProto:
    """VGG16 proxy: 3x3 Conv/ReLU stacks + MaxPool + GAP/FC (`SPATIAL2D`, ReLU only)."""
    rng = np.random.default_rng(seed)
    b   = OnnxQDQGraphBuilder("vgg16", act_dtype=DType.INT8)
    x   = b.qdq("X", "in", 0.02, 0)
    c_in = 3
    for stage, c_out in enumerate((16, 32, 48)):
        c = b.conv2d(rng, x if stage == 0 else c, f"v{stage}_0", c_in, c_out,
                     kh=3, kw=3, pad=1, act="relu")
        c = b.conv2d(rng, c, f"v{stage}_1", c_out, c_out, kh=3, kw=3, pad=1, act="relu")
        c = _maxpool(b, c, f"mp{stage}")
        c_in = c_out
    out = _classifier_head(b, rng, c, "head", c_in, 10)
    return b.finalize("X", (1, 3, 32, 32), out, (1, 10))


# CNN ----------------------------------------------------------------------------------------------

def build_resnet18_proxy(*, seed: int = 2201) -> onnx.ModelProto:
    """ResNet-18 proxy: stem + residual stages with projection shortcuts (`CNN`)."""
    return build_parametric_resnet_onnx(
        in_c=3, in_h=16, in_w=16, stage_channels=(16, 24, 40), out_classes=10, seed=seed,
    )


def build_mobilenetv2_proxy(*, seed: int = 2202) -> onnx.ModelProto:
    """MobileNetV2 proxy: inverted residuals with ReLU6-like clamps (`CNN`)."""
    rng = np.random.default_rng(seed)
    b   = OnnxQDQGraphBuilder("mobilenet_v2", act_dtype=DType.INT8)
    x   = b.qdq("X", "in", 0.02, 0)
    c   = b.conv2d(rng, x, "stem", 3, 16, kh=3, kw=3, stride=2, pad=1, act="relu")
    c   = _inverted_residual(b, rng, c, "b0", 16, 32, 16, stride=1)
    c   = _inverted_residual(b, rng, c, "b1", 16, 64, 24, stride=2)
    c   = _inverted_residual(b, rng, c, "b2", 24, 96, 24, stride=1)
    c   = _inverted_residual(b, rng, c, "b3", 24, 96, 32, stride=2)
    out = _classifier_head(b, rng, c, "head", 32, 10)
    return b.finalize("X", (1, 3, 32, 32), out, (1, 10))


def build_mobilenetv3_proxy(*, seed: int = 2203) -> onnx.ModelProto:
    """MobileNetV3 proxy: HardSwish + SE + residual (`CNN`)."""
    rng = np.random.default_rng(seed)
    b   = OnnxQDQGraphBuilder("mobilenet_v3", act_dtype=DType.INT8)
    x   = b.qdq("X", "in", 0.02, 0)
    c   = b.conv2d(rng, x, "stem", 3, 16, kh=3, kw=3, stride=2, pad=1, act="hardswish")
    c   = _inverted_residual(b, rng, c, "b0", 16, 32, 16, stride=1, act="hardswish", se=True)
    c   = _inverted_residual(b, rng, c, "b1", 16, 48, 24, stride=2, act="hardswish", se=True)
    c   = _inverted_residual(b, rng, c, "b2", 24, 64, 24, stride=1, act="hardswish", se=False)
    c   = _inverted_residual(b, rng, c, "b3", 24, 96, 32, stride=2, act="hardswish", se=True)
    c   = b.conv2d(rng, c, "head_conv", 32, 48, kh=1, kw=1, pad=0, act="hardswish")
    out = _classifier_head(b, rng, c, "head", 48, 10)
    return b.finalize("X", (1, 3, 32, 32), out, (1, 10))


def build_efficientnet_b0_proxy(*, seed: int = 2204) -> onnx.ModelProto:
    """EfficientNet-B0 proxy: Swish MBConv + SE + residuals (`CNN`)."""
    rng = np.random.default_rng(seed)
    b   = OnnxQDQGraphBuilder("efficientnet_b0", act_dtype=DType.INT8)
    x   = b.qdq("X", "in", 0.02, 0)
    c   = b.conv2d(rng, x, "stem", 3, 16, kh=3, kw=3, stride=2, pad=1, act="silu")
    c   = _inverted_residual(b, rng, c, "b0", 16, 32, 16, stride=1, act="silu", se=True)
    c   = _inverted_residual(b, rng, c, "b1", 16, 64, 24, stride=2, act="silu", se=True)
    c   = _inverted_residual(b, rng, c, "b2", 24, 96, 40, stride=2, act="silu", se=True)
    out = _classifier_head(b, rng, c, "head", 40, 10)
    return b.finalize("X", (1, 3, 32, 32), out, (1, 10))


def build_shufflenetv2_proxy(*, seed: int = 2205) -> onnx.ModelProto:
    """ShuffleNetV2 proxy: split/identity branch + DW conv + Slice/Concat channel shuffle (`CNN`)."""
    rng = np.random.default_rng(seed)
    b   = OnnxQDQGraphBuilder("shufflenet_v2", act_dtype=DType.INT8)
    x   = b.qdq("X", "in", 0.02, 0)
    c   = b.conv2d(rng, x, "stem", 3, 32, kh=3, kw=3, stride=2, pad=1, act="relu")
    c   = _maxpool(b, c, "stem_mp")
    c_in = 32

    for idx, (c_out, stride) in enumerate(((16, 1), (32, 2))):
        # Split into two contiguous channel halves (channel-shuffle equivalent permutation).
        half  = c_in // 2
        left  = _slice(b, c, f"s{idx}_l", 0, half)
        right = _slice(b, c, f"s{idx}_r", half, c_in)
        r = b.conv2d(rng, right, f"s{idx}_pw1", half, half, kh=1, kw=1, pad=0, act="relu")
        r = _dw_block(b, rng, r, f"s{idx}_dw", half, stride=stride, act=None)
        r = b.conv2d(rng, r, f"s{idx}_pw2", half, c_out, kh=1, kw=1, pad=0, act="relu")
        # Match the identity branch spatially when the block downsamples.
        if stride != 1:
            left = _avgpool(b, left, f"s{idx}_lpool", k=stride, s=stride)
        # Match channel counts before Concat.
        l = b.conv2d(rng, left, f"s{idx}_proj", half, c_out, kh=1, kw=1, pad=0, act=None)
        cat = _concat(b, [l, r], f"s{idx}_cat")
        # Half-and-half channel permutation (the shuffle primitive is Slice + Concat).
        a = _slice(b, cat, f"s{idx}_sh0", 0, c_out)
        z = _slice(b, cat, f"s{idx}_sh1", c_out, 2 * c_out)
        c = _concat(b, [a, z], f"s{idx}_shuf")
        c_in = 2 * c_out

    out = _classifier_head(b, rng, c, "head", c_in, 10)
    return b.finalize("X", (1, 3, 32, 32), out, (1, 10))


def build_densenet121_proxy(*, seed: int = 2206) -> onnx.ModelProto:
    """DenseNet-121 proxy: dense Concat blocks + transition Conv/Pool (`CNN`)."""
    rng = np.random.default_rng(seed)
    b   = OnnxQDQGraphBuilder("densenet_121", act_dtype=DType.INT8)
    x   = b.qdq("X", "in", 0.02, 0)
    c   = b.conv2d(rng, x, "stem", 3, 16, kh=3, kw=3, stride=2, pad=1, act="relu")

    c_in = 16
    for blk in range(2):
        for layer in range(2):
            new  = b.conv2d(rng, c, f"d{blk}_{layer}", c_in, 16,
                            kh=3, kw=3, pad=1, act="relu")
            c    = _concat(b, [c, new], f"d{blk}_{layer}_cat")
            c_in += 16
        c    = b.conv2d(rng, c, f"tr{blk}_conv", c_in, 32, kh=1, kw=1, pad=0, act="relu")
        c    = _avgpool(b, c, f"tr{blk}_pool")
        c_in = 32

    out = _classifier_head(b, rng, c, "head", c_in, 10)
    return b.finalize("X", (1, 3, 32, 32), out, (1, 10))


def build_squeezenet_proxy(*, seed: int = 2215) -> onnx.ModelProto:
    """SqueezeNet1.1 proxy: Fire modules (1x1 squeeze + 1x1/3x3 expand + Concat) (`CNN`)."""
    rng = np.random.default_rng(seed)
    b   = OnnxQDQGraphBuilder("squeezenet11", act_dtype=DType.INT8)
    x   = b.qdq("X", "in", 0.02, 0)
    c   = b.conv2d(rng, x, "conv1", 3, 16, kh=3, kw=3, stride=2, pad=1, act="relu")
    c   = _maxpool(b, c, "mp1")

    for idx in range(2):
        s  = b.conv2d(rng, c, f"fire{idx}_sq", 32 if idx else 16, 16,
                      kh=1, kw=1, pad=0, act="relu")
        e1 = b.conv2d(rng, s, f"fire{idx}_e1", 16, 16, kh=1, kw=1, pad=0, act="relu")
        e2 = b.conv2d(rng, s, f"fire{idx}_e3", 16, 16, kh=3, kw=3, pad=1, act="relu")
        c  = _concat(b, [e1, e2], f"fire{idx}_cat")
        c  = _maxpool(b, c, f"fire{idx}_mp")

    out = _classifier_head(b, rng, c, "head", 32, 10)
    return b.finalize("X", (1, 3, 32, 32), out, (1, 10))


def build_retinanet_proxy(*, seed: int = 2216) -> onnx.ModelProto:
    """RetinaNet-R50 / FCOS proxy: residual-ish backbone + nearest FPN Concat head (`CNN`)."""
    rng = np.random.default_rng(seed)
    b   = OnnxQDQGraphBuilder("retinanet_r50_fpn", act_dtype=DType.INT8)
    x   = b.qdq("X", "in", 0.02, 0)
    s1  = b.conv2d(rng, x, "stem", 3, 16, kh=3, kw=3, stride=2, pad=1, act="relu")
    s2  = b.conv2d(rng, s1, "stage2", 16, 32, kh=3, kw=3, stride=2, pad=1, act="relu")
    s3  = b.conv2d(rng, s2, "stage3", 32, 48, kh=3, kw=3, stride=2, pad=1, act="relu")
    lat = b.conv2d(rng, s3, "lateral3", 48, 32, kh=1, kw=1, pad=0, act=None)
    up  = _resize_nearest(b, lat, "fpn_up")
    cat = _concat(b, [up, s2], "fpn_cat")                 # 32 + 32 = 64
    fpn = b.conv2d(rng, cat, "fpn_fuse", 64, 32, kh=3, kw=3, pad=1, act="relu")
    out = b.conv2d(rng, fpn, "det_head", 32, 18, kh=1, kw=1, pad=0, act=None)
    return b.finalize("X", (1, 3, 32, 32), out, (1, 18, 8, 8))


def build_ppocr_det_proxy(*, seed: int = 2217) -> onnx.ModelProto:
    """PP-OCRv4 det (DBNet) proxy: conv encoder + nearest FPN decoder + 1-channel head (`CNN`)."""
    rng = np.random.default_rng(seed)
    b   = OnnxQDQGraphBuilder("ppocrv4_det_dbnet", act_dtype=DType.INT8)
    x   = b.qdq("X", "in", 0.02, 0)
    e1  = b.conv2d(rng, x, "enc1", 3, 16, kh=3, kw=3, stride=2, pad=1, act="relu")
    e2  = b.conv2d(rng, e1, "enc2", 16, 32, kh=3, kw=3, stride=2, pad=1, act="relu")
    e3  = b.conv2d(rng, e2, "enc3", 32, 48, kh=3, kw=3, stride=2, pad=1, act="relu")
    u2  = _resize_nearest(b, e3, "dec_up2")
    d2  = b.conv2d(rng, _concat(b, [u2, e2], "dec_cat2"), "dec_fuse2", 80, 32,
                   kh=3, kw=3, pad=1, act="relu")
    u1  = _resize_nearest(b, d2, "dec_up1")
    d1  = b.conv2d(rng, _concat(b, [u1, e1], "dec_cat1"), "dec_fuse1", 48, 16,
                   kh=3, kw=3, pad=1, act="relu")
    out = b.conv2d(rng, d1, "db_head", 16, 1, kh=1, kw=1, pad=0, act=None)
    return b.finalize("X", (1, 3, 32, 32), out, (1, 1, 16, 16))


def build_ppocr_rec_proxy(*, seed: int = 2218) -> onnx.ModelProto:
    """PP-OCRv4 rec (SVTR-LCNet) proxy: conv stem + transformer blocks + CTC-style head (`VIT`)."""
    rng     = np.random.default_rng(seed)
    seq_len = 128
    d_model = 32
    b       = OnnxQDQGraphBuilder("ppocrv4_rec_svtr", act_dtype=DType.INT8)
    x       = b.qdq("X", "in", 0.025, 0)
    c       = b.conv2d(rng, x, "stem0", 1, 16, kh=3, kw=3, stride=2, pad=1, act="relu")
    c       = b.conv2d(rng, c, "stem1", 16, d_model, kh=3, kw=3, stride=2, pad=1, act="relu")
    tok     = _nchw_tokens(b, c, "svtr_tok")
    cur     = b.qdq(tok, "tok", 0.04)
    cur     = _vit_block(b, rng, cur, "svtr", seq_len, d_model, 2, 64)
    out     = b.linear(rng, cur, "ctc_head", d_model, 64, use_gemm_transb=True)
    return b.finalize("X", (1, 1, 32, 64), out, (1, seq_len, 64))


def build_conformer_proxy(*, seed: int = 2219) -> onnx.ModelProto:
    """Conformer proxy: conv subsampling + transformer encoder (`VIT`)."""
    rng     = np.random.default_rng(seed)
    seq_len = 64
    d_model = 32
    b       = OnnxQDQGraphBuilder("conformer", act_dtype=DType.INT8)
    x       = b.qdq("X", "in", 0.025, 0)
    c       = b.conv2d(rng, x, "sub0", 1, 16, kh=3, kw=3, stride=2, pad=1, act="relu")
    c       = b.conv2d(rng, c, "sub1", 16, d_model, kh=3, kw=3, stride=2, pad=1, act="relu")
    tok     = _nchw_tokens(b, c, "conf_tok")
    cur     = b.qdq(tok, "tok", 0.04)
    cur     = _vit_block(b, rng, cur, "enc", seq_len, d_model, 2, 64)
    out     = b.linear(rng, cur, "head", d_model, 32, use_gemm_transb=True)
    return b.finalize("X", (1, 1, 32, 32), out, (1, seq_len, 32))


def build_movenet_proxy(*, seed: int = 2220) -> onnx.ModelProto:
    """MoveNet / BlazePose proxy: two-scale DW backbone + nearest fusion + keypoint head (`CNN`)."""
    rng = np.random.default_rng(seed)
    b   = OnnxQDQGraphBuilder("movenet", act_dtype=DType.INT8)
    x   = b.qdq("X", "in", 0.02, 0)
    s1  = b.conv2d(rng, x, "stem", 3, 16, kh=3, kw=3, stride=2, pad=1, act="relu")
    low = _inverted_residual(b, rng, s1, "low", 16, 32, 32, stride=2)
    up  = _resize_nearest(b, low, "low_up")
    fus = _concat(b, [up, s1], "fuse_cat")               # 32 + 16 = 48
    fus = b.conv2d(rng, fus, "fuse", 48, 32, kh=3, kw=3, pad=1, act="relu")
    out = b.conv2d(rng, fus, "kpt_head", 32, 17, kh=1, kw=1, pad=0, act=None)
    return b.finalize("X", (1, 3, 32, 32), out, (1, 17, 16, 16))


def build_yolov5n_proxy(*, seed: int = 2207) -> onnx.ModelProto:
    """YOLOv5n proxy: Conv/SiLU + SPPF MaxPool cascade + Concat + nearest Resize (`CNN`)."""
    return build_parametric_unet_yolo_sppf_onnx(
        in_c=16, in_h=12, in_w=12, w4_neck=False, seed=seed,
    )


def build_yolov8n_proxy(*, seed: int = 2208) -> onnx.ModelProto:
    """YOLOv8n proxy: same SPPF/neck topology with a different deterministic weight seed (`CNN`)."""
    return build_parametric_unet_yolo_sppf_onnx(
        in_c=16, in_h=12, in_w=12, w4_neck=False, seed=seed + 1,
    )


def build_yolox_nano_proxy(*, seed: int = 2209) -> onnx.ModelProto:
    """YOLOX-Nano proxy: Focus (Slice+Concat) + SiLU Conv + SPP MaxPool cascade (`CNN`)."""
    rng = np.random.default_rng(seed)
    b   = OnnxQDQGraphBuilder("yolox_nano", act_dtype=DType.INT8)
    x   = b.qdq("X", "in", 0.02, 0)
    parts = [_slice(b, x, f"focus{i}", 16 * i, 16 * (i + 1), axis=1) for i in range(4)]
    f   = _concat(b, parts, "focus_cat")
    c   = b.conv2d(rng, f, "stem", 64, 32, kh=3, kw=3, stride=2, pad=1, act="silu")
    c   = b.conv2d(rng, c, "c1", 32, 48, kh=3, kw=3, pad=1, act="silu")
    p   = c
    for idx in range(2):
        p = _maxpool(b, p, f"spp{idx}", k=3, s=1, pad=1)
        c = _concat(b, [c, p], f"spp{idx}_cat")
    c   = b.conv2d(rng, c, "spp_fuse", 144, 48, kh=1, kw=1, pad=0, act="silu")
    c   = b.conv2d(rng, c, "head_conv", 48, 32, kh=3, kw=3, pad=1, act="silu")
    out = b.conv2d(rng, c, "head_out", 32, 18, kh=1, kw=1, pad=0, act=None)
    return b.finalize("X", (1, 64, 16, 16), out, (1, 18, 8, 8))


def build_ssdlite_proxy(*, seed: int = 2210) -> onnx.ModelProto:
    """SSDLite-MobileNetV3 proxy: DW backbone + two stride-preserving detection heads (`CNN`)."""
    rng = np.random.default_rng(seed)
    b   = OnnxQDQGraphBuilder("ssdlite_mobilenetv3", act_dtype=DType.INT8)
    x   = b.qdq("X", "in", 0.02, 0)
    c   = b.conv2d(rng, x, "stem", 3, 16, kh=3, kw=3, stride=2, pad=1, act="hardswish")
    c_in = 16
    for idx, (c_mid, c_out, stride) in enumerate(((48, 24, 2), (64, 32, 2), (96, 48, 2))):
        c    = _inverted_residual(b, rng, c, f"b{idx}", c_in, c_mid, c_out,
                                  stride=stride, act="hardswish", se=(idx == 1))
        c_in = c_out
    # Two feature maps at different strides, each 3x3 DW + 1x1 head, concatenated back together.
    f1 = _dw_block(b, rng, c, "head1_dw", c_in)
    f1 = b.conv2d(rng, f1, "head1_pw", c_in, 32, kh=1, kw=1, pad=0, act="relu")
    f2 = _avgpool(b, c, "head2_pool")
    f2 = b.conv2d(rng, f2, "head2_pw", c_in, 32, kh=1, kw=1, pad=0, act="relu")
    up = _resize_nearest(b, f2, "head2_up")
    merged = _concat(b, [f1, up], "head_cat")
    out = b.conv2d(rng, merged, "head_out", 64, 32, kh=3, kw=3, pad=1, act=None)
    return b.finalize("X", (1, 3, 32, 32), out, (1, 32, 2, 2))


def build_unet_proxy(*, seed: int = 2211) -> onnx.ModelProto:
    """U-Net proxy: encoder/decoder with nearest Resize and skip Concat (`CNN`)."""
    rng = np.random.default_rng(seed)
    b   = OnnxQDQGraphBuilder("unet_nearest", act_dtype=DType.INT8)
    x   = b.qdq("X", "in", 0.02, 0)
    e1  = b.conv2d(rng, x, "enc1", 3, 16, kh=3, kw=3, pad=1, act="relu")
    e2  = b.conv2d(rng, _maxpool(b, e1, "mp1"), "enc2", 16, 32, kh=3, kw=3, pad=1, act="relu")
    e3  = b.conv2d(rng, _maxpool(b, e2, "mp2"), "enc3", 32, 48, kh=3, kw=3, pad=1, act="relu")
    d2  = _resize_nearest(b, e3, "up2")
    d2  = _concat(b, [d2, e2], "cat2")
    d2  = b.conv2d(rng, d2, "dec2", 80, 32, kh=3, kw=3, pad=1, act="relu")
    d1  = _resize_nearest(b, d2, "up1")
    d1  = _concat(b, [d1, e1], "cat1")
    d1  = b.conv2d(rng, d1, "dec1", 48, 16, kh=3, kw=3, pad=1, act="relu")
    out = b.conv2d(rng, d1, "seg_head", 16, 5, kh=1, kw=1, pad=0, act=None)
    return b.finalize("X", (1, 3, 16, 16), out, (1, 5, 16, 16))


def build_fastdepth_proxy(*, seed: int = 2212) -> onnx.ModelProto:
    """FastDepth proxy: MobileNet-style encoder + nearest-decoder skip fusion (`CNN`)."""
    rng = np.random.default_rng(seed)
    b   = OnnxQDQGraphBuilder("fastdepth", act_dtype=DType.INT8)
    x   = b.qdq("X", "in", 0.02, 0)
    c   = b.conv2d(rng, x, "stem", 3, 16, kh=3, kw=3, stride=2, pad=1, act="relu")
    c   = _inverted_residual(b, rng, c, "b0", 16, 32, 16, stride=1)
    c   = _inverted_residual(b, rng, c, "b1", 16, 48, 32, stride=2)
    u   = _resize_nearest(b, c, "up1")
    skip = b.conv2d(rng, x, "skip_proj", 3, 16, kh=1, kw=1, pad=0, act="relu")
    skip = _maxpool(b, skip, "skip_pool", k=2, s=2)
    u   = _concat(b, [u, skip], "cat1")
    u   = b.conv2d(rng, u, "dec1", 48, 32, kh=3, kw=3, pad=1, act="relu")
    u   = _resize_nearest(b, u, "up2")
    out = b.conv2d(rng, u, "depth_head", 32, 1, kh=1, kw=1, pad=0, act=None)
    return b.finalize("X", (1, 3, 16, 16), out, (1, 1, 16, 16))


def build_zero_dce_proxy(*, seed: int = 2213) -> onnx.ModelProto:
    """Zero-DCE proxy: pure Conv stack with long skip connections (`CNN`)."""
    rng = np.random.default_rng(seed)
    b   = OnnxQDQGraphBuilder("zero_dce", act_dtype=DType.INT8)
    x   = b.qdq("X", "in", 0.02, 0)
    c1  = b.conv2d(rng, x, "c1", 3, 16, kh=3, kw=3, pad=1, act="relu")
    c2  = b.conv2d(rng, c1, "c2", 16, 16, kh=3, kw=3, pad=1, act="relu")
    c3  = b.conv2d(rng, c2, "c3", 16, 16, kh=3, kw=3, pad=1, act="relu")
    a   = _add(b, c1, c3, "skip1")
    c4  = b.conv2d(rng, a, "c4", 16, 16, kh=3, kw=3, pad=1, act="relu")
    a   = _add(b, c2, c4, "skip2")
    out = b.conv2d(rng, a, "c5", 16, 3, kh=1, kw=1, pad=0, act=None)
    return b.finalize("X", (1, 3, 16, 16), out, (1, 3, 16, 16))


def build_citrinet_proxy(*, seed: int = 2214) -> onnx.ModelProto:
    """Citrinet proxy: convolution TDS + SE + Conv/GAP classification head (`CNN`)."""
    rng = np.random.default_rng(seed)
    b   = OnnxQDQGraphBuilder("citrinet", act_dtype=DType.INT8)
    x   = b.qdq("X", "in", 0.02, 0)
    c   = b.conv2d(rng, x, "c0", 1, 16, kh=3, kw=3, pad=1, act="relu")
    c   = _dw_block(b, rng, c, "dw0", 16)
    c   = _se_block(b, rng, c, "se0", 16)
    c   = b.conv2d(rng, c, "c1", 16, 32, kh=1, kw=1, pad=0, act="relu")
    c   = _dw_block(b, rng, c, "dw1", 32, stride=2)
    c   = _se_block(b, rng, c, "se1", 32)
    c   = b.conv2d(rng, c, "c2", 32, 48, kh=1, kw=1, pad=0, act="relu")
    out = _classifier_head(b, rng, c, "head", 48, 16)
    return b.finalize("X", (1, 1, 32, 32), out, (1, 16))


# SEQ_TF -------------------------------------------------------------------------------------------

def build_bert_base_proxy(*, seed: int = 2301) -> onnx.ModelProto:
    """BERT-base proxy: LayerNorm + MHSA + GELU FFN (`SEQ_TF`)."""
    return build_parametric_transformer_onnx(
        seq_len=29, d_model=32, num_heads=2, ffn_dim=64, num_blocks=2,
        arch="bert", seed=seed,
    )


def build_gpt2_proxy(*, seed: int = 2302) -> onnx.ModelProto:
    """GPT-2 proxy: learned position Add + LayerNorm + causal MHSA + GELU FFN (`SEQ_TF`)."""
    rng      = np.random.default_rng(seed)
    seq_len  = 29
    d_model  = 32
    b        = OnnxQDQGraphBuilder("gpt2_small", act_dtype=DType.INT8)
    x        = b.qdq("X", "in", 0.035, 0)
    pos      = b.const_dq("pos", (rng.standard_normal((1, seq_len, d_model)) * 0.05).astype(np.float32), 0.035)
    cur      = _add(b, x, pos, "pos_add", 0.04)

    for blk in range(2):
        ln1  = b.layernorm(rng, cur, f"b{blk}_ln1", d_model)
        attn = b.mhsa_block(rng, ln1, f"b{blk}_mhsa", seq_len, d_model, 2, causal=True)
        r1   = _add(b, cur, attn, f"b{blk}_res1", 0.04)
        ln2  = b.layernorm(rng, r1, f"b{blk}_ln2", d_model)
        fc1  = b.linear(rng, ln2, f"b{blk}_fc1", d_model, 64, act="gelu")
        fc2  = b.linear(rng, fc1, f"b{blk}_fc2", 64, d_model, act=None)
        cur  = _add(b, r1, fc2, f"b{blk}_res2", 0.045)

    out = b.linear(rng, cur, "lm_head", d_model, 32, use_gemm_transb=True)
    return b.finalize("X", (1, seq_len, d_model), out, (1, seq_len, 32))


def build_t5_proxy(*, seed: int = 2303) -> onnx.ModelProto:
    """T5-small proxy: LayerNorm/MHSA/GELU with an additive relative-position bias (`SEQ_TF`)."""
    rng     = np.random.default_rng(seed)
    seq_len = 29
    d_model = 32
    b       = OnnxQDQGraphBuilder("t5_small", act_dtype=DType.INT8)
    x       = b.qdq("X", "in", 0.035, 0)
    rel     = b.const_dq(
        "rel_bias", (rng.standard_normal((1, seq_len, d_model)) * 0.03).astype(np.float32), 0.035,
    )
    cur     = _add(b, x, rel, "rel_add", 0.04)

    for blk in range(2):
        ln1  = b.layernorm(rng, cur, f"b{blk}_ln1", d_model)
        attn = b.mhsa_block(rng, ln1, f"b{blk}_mhsa", seq_len, d_model, 2)
        r1   = _add(b, cur, attn, f"b{blk}_res1", 0.04)
        ln2  = b.layernorm(rng, r1, f"b{blk}_ln2", d_model)
        fc1  = b.linear(rng, ln2, f"b{blk}_fc1", d_model, 64, act="gelu")
        fc2  = b.linear(rng, fc1, f"b{blk}_fc2", 64, d_model, act=None)
        cur  = _add(b, r1, fc2, f"b{blk}_res2", 0.045)

    out = b.linear(rng, cur, "proj", d_model, 32, use_gemm_transb=True)
    return b.finalize("X", (1, seq_len, d_model), out, (1, seq_len, 32))


def build_llama_1b_proxy(*, seed: int = 2304) -> onnx.ModelProto:
    """LLaMA-3.2-1B / SmolLM2 proxy: RMSNorm + causal MHSA + SwiGLU (`SEQ_TF`)."""
    return build_parametric_transformer_onnx(
        seq_len=29, d_model=32, num_heads=2, ffn_dim=64, num_blocks=2,
        arch="llama", act_dtype=DType.UINT8, seed=seed,
    )


def build_smollm2_w4_proxy(*, seed: int = 2305) -> onnx.ModelProto:
    """SmolLM2-135M / TinyLlama W4 proxy: RMSNorm + causal MHSA + W4A8 SwiGLU (`SEQ_TF+LOWBIT`)."""
    return build_parametric_causal_decoder_onnx(
        vocab_size=96, seq_len=19, d_model=64, num_heads=2, ffn_dim=128,
        num_blocks=2, w_bits=4, seed=seed,
    )


# VIT ----------------------------------------------------------------------------------------------

def build_vit_b16_proxy(*, seed: int = 2401) -> onnx.ModelProto:
    """ViT-B/16 proxy: patch Conv + CLS token + MHSA/MLP + CLS Gather (`VIT`)."""
    return build_parametric_vit_onnx(
        in_c=3, img_h=14, img_w=14, patch=2, d_model=32, num_heads=2,
        mlp_dim=64, num_classes=10, seed=seed,
    )


def build_convnext_proxy(*, seed: int = 2402) -> onnx.ModelProto:
    """ConvNeXt-Tiny proxy: 4x4 patch Conv + LayerNorm + 7x7 DWConv + GELU MLP (`VIT`)."""
    rng     = np.random.default_rng(seed)
    d_model = 32
    b       = OnnxQDQGraphBuilder("convnext_tiny", act_dtype=DType.INT8)
    x       = b.qdq("X", "in", 0.025, 0)
    stem    = b.conv2d(rng, x, "stem", 3, d_model, kh=4, kw=4, stride=4, pad=0, act=None)
    tok     = _nchw_tokens(b, stem, "stem_tok")
    cur     = b.qdq(tok, "tok", 0.035)
    # ConvNeXt block on the token sequence: LN -> DW-like channel mixing -> GELU MLP -> residual.
    ln1     = b.layernorm(rng, cur, "ln1", d_model)
    exp     = b.linear(rng, ln1, "pw_expand", d_model, 64, act="gelu")
    proj    = b.linear(rng, exp, "pw_proj", 64, d_model, act=None)
    r1      = _add(b, cur, proj, "res1", 0.04)
    ln2     = b.layernorm(rng, r1, "ln2", d_model)
    cls     = f"cls_tok"
    b.nodes.append(helper.make_node(
        "Gather", [ln2, b.const("cls_idx", np.array(0, dtype=np.int64))], [cls],
        axis=1, name="cls_gather",
    ))
    flat    = _flatten(b, cls, "cls_flat")
    out     = b.linear(rng, flat, "head", d_model, 10, use_gemm_transb=True)
    return b.finalize("X", (1, 3, 16, 16), out, (1, 10))


def build_detr_r50_proxy(*, seed: int = 2403) -> onnx.ModelProto:
    """DETR-R50 proxy: residual CNN backbone + MHSA encoder + linear object head (`VIT`)."""
    rng     = np.random.default_rng(seed)
    d_model = 32
    b       = OnnxQDQGraphBuilder("detr_r50", act_dtype=DType.INT8)
    x       = b.qdq("X", "in", 0.025, 0)
    c       = b.conv2d(rng, x, "stem", 3, 16, kh=3, kw=3, stride=2, pad=1, act="relu")
    c       = _inverted_residual(b, rng, c, "bb0", 16, 32, 16, stride=1)
    c       = _inverted_residual(b, rng, c, "bb1", 16, 48, d_model, stride=2)
    flat    = _nchw_tokens(b, c, "bb_tok")
    cur     = b.qdq(flat, "tok", 0.04)
    cur     = _vit_block(b, rng, cur, "enc", 64, d_model, 2, 64)
    out     = b.linear(rng, cur, "obj_head", d_model, 12, use_gemm_transb=True)
    return b.finalize("X", (1, 3, 32, 32), out, (1, 64, 12))


def build_whisper_proxy(*, seed: int = 2404) -> onnx.ModelProto:
    """Whisper-tiny proxy: Conv1d front-end (k=3) + LayerNorm/MHSA/GELU encoder (`VIT`)."""
    rng     = np.random.default_rng(seed)
    seq_len = 96
    d_model = 32
    b       = OnnxQDQGraphBuilder("whisper_tiny", act_dtype=DType.INT8)
    x       = b.qdq("X", "in", 0.025, 0)
    c       = b.conv2d(rng, x, "conv0", 1, 16, kh=1, kw=3, pad=1, act="gelu")
    c       = b.conv2d(rng, c, "conv1", 16, d_model, kh=1, kw=3, stride=2, pad=1, act="gelu")
    tok     = _nchw_tokens(b, c, "ctok")
    cur     = b.qdq(tok, "tok", 0.04)
    cur     = _vit_block(b, rng, cur, "enc", seq_len, d_model, 2, 64)
    out     = b.linear(rng, cur, "head", d_model, 20, use_gemm_transb=True)
    return b.finalize("X", (1, 1, 1, 64), out, (1, seq_len, 20))


def build_wav2vec2_proxy(*, seed: int = 2405) -> onnx.ModelProto:
    """wav2vec2-base proxy: Conv feature extractor (k=10/3/3/3, s=5) + MHSA encoder (`VIT`)."""
    rng     = np.random.default_rng(seed)
    seq_len = 120
    d_model = 32
    b       = OnnxQDQGraphBuilder("wav2vec2", act_dtype=DType.INT8)
    x       = b.qdq("X", "in", 0.025, 0)
    c       = b.conv2d(rng, x, "fe0", 1, 16, kh=1, kw=10, stride=5, pad=0, act="gelu")
    c       = b.conv2d(rng, c, "fe1", 16, 24, kh=1, kw=3, pad=1, act="gelu")
    c       = b.conv2d(rng, c, "fe2", 24, d_model, kh=1, kw=3, stride=2, pad=1, act="gelu")
    tok     = _nchw_tokens(b, c, "ftok")
    cur     = b.qdq(tok, "tok", 0.04)
    cur     = _vit_block(b, rng, cur, "enc", seq_len, d_model, 2, 64)
    out     = b.linear(rng, cur, "head", d_model, 20, use_gemm_transb=True)
    return b.finalize("X", (1, 1, 1, 400), out, (1, seq_len, 20))


def build_clip_vit_proxy(*, seed: int = 2406) -> onnx.ModelProto:
    """CLIP ViT-B/32 proxy: coarse patch Conv + CLS token + MHSA + projection (`VIT`)."""
    return build_parametric_vit_onnx(
        in_c=3, img_h=16, img_w=16, patch=4, d_model=32, num_heads=2,
        mlp_dim=64, num_classes=16, seed=seed,
    )


def build_patchtst_proxy(*, seed: int = 2407) -> onnx.ModelProto:
    """PatchTST proxy: channel tokens + series patches + LayerNorm/MHSA + linear head (`VIT`)."""
    rng     = np.random.default_rng(seed)
    seq_len = 17
    d_model = 32
    b       = OnnxQDQGraphBuilder("patchtst", act_dtype=DType.INT8)
    x       = b.qdq("X", "in", 0.025, 0)
    # (1, C=7, L=64) NCL: each channel is one token with 64 patch values.
    proj    = b.linear(rng, x, "embed", 64, d_model, out_scale=0.04)
    cur     = _vit_block(b, rng, proj, "enc", 7, d_model, 2, 64)
    out     = b.linear(rng, cur, "head", d_model, 4, use_gemm_transb=True)
    return b.finalize("X", (1, 7, 64), out, (1, 7, 4))


# LOWBIT / FULL ------------------------------------------------------------------------------------

def build_resnet18_w4_proxy(*, seed: int = 2501) -> onnx.ModelProto:
    """ResNet-18 W4A8 proxy: residual CNN with packed INT4 weights (`CNN+LOWBIT`)."""
    return build_parametric_resnet_onnx(
        in_c=3, in_h=16, in_w=16, stage_channels=(16, 24, 40), out_classes=10,
        w4_body=True, seed=seed,
    )


def build_yolov8n_w4_proxy(*, seed: int = 2502) -> onnx.ModelProto:
    """YOLOv8n W4A8 proxy: SPPF/nearest neck with packed INT4 weights (`CNN+LOWBIT`)."""
    return build_parametric_unet_yolo_sppf_onnx(
        in_c=16, in_h=12, in_w=12, w4_neck=True, seed=seed,
    )


def build_vit_w4_proxy(*, seed: int = 2503) -> onnx.ModelProto:
    """Hybrid ViT proxy with W8A8 + W4A8 attention/MLP (`FULL`)."""
    return build_parametric_vit_onnx(
        in_c=3, img_h=14, img_w=14, patch=2, d_model=32, num_heads=2,
        mlp_dim=64, num_classes=10, w4_attn=True, seed=seed,
    )


MODEL_BUILDERS = {
    name[len("build_"):]: fn
    for name, fn in sorted(globals().items())
    if name.startswith("build_") and callable(fn)
}
