#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Pure-NumPy fast trainers, activation calibrators & QDQ / W4A8 / MatMulNBits ONNX builders (`bench.models`)."""

from __future__ import annotations

import math
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from litexnn.common import pack_int4_nibbles


# Quantization & Calibration Helpers ---------------------------------------------------------------

def calibrate_asymmetric_int8(arr: np.ndarray, symmetric: bool = False) -> tuple[float, int]:
    """Calibrate `(scale, zp)` in `INT8 [-128, 127]` from real calibration activations."""
    flat = np.asarray(arr, dtype=np.float32).reshape(-1)
    if flat.size == 0:
        return 0.05, 0
    lo = float(np.percentile(flat, 0.05))
    hi = float(np.percentile(flat, 99.95))
    if symmetric:
        amax = max(abs(lo), abs(hi), 1e-4)
        return float(amax / 127.0), 0
    lo = min(lo, 0.0)
    hi = max(hi, 0.0)
    if (hi - lo) < 1e-4:
        return 0.01, 0
    scale = (hi - lo) / 255.0
    zp    = int(np.clip(np.rint(-128.0 - lo / scale), -128, 127))
    return float(scale), zp


def append_qdq(
    nodes: list[onnx.NodeProto],
    inits: list[onnx.TensorProto],
    src_name: str,
    tag: str,
    scale: float,
    zp: int,
) -> str:
    sc_n = f"{tag}_sc"
    zp_n = f"{tag}_zp"
    q_n  = f"{tag}_q"
    dq_n = f"{tag}_dq"
    inits.extend([
        numpy_helper.from_array(np.array(scale, dtype=np.float32), sc_n),
        numpy_helper.from_array(np.array(zp, dtype=np.int8), zp_n),
    ])
    nodes.append(helper.make_node("QuantizeLinear", [src_name, sc_n, zp_n], [q_n]))
    nodes.append(helper.make_node("DequantizeLinear", [q_n, sc_n, zp_n], [dq_n]))
    return dq_n


def add_weight_dq_2d(
    nodes: list[onnx.NodeProto],
    inits: list[onnx.TensorProto],
    prefix: str,
    w_kn_fp: np.ndarray,
    *,
    w_bits: int = 8,
    group_size: int = 0,
) -> str:
    """Export a trained 2D `[K, N]` weight matrix as `INT8` or `INT4` (`per-channel` or `group_size`)."""
    mat = np.ascontiguousarray(w_kn_fp, dtype=np.float32)
    k_cols, n_cols = mat.shape
    if w_bits == 8:
        sc = np.maximum(np.max(np.abs(mat), axis=0) / 127.0, 1e-5).astype(np.float32)
        wq = np.clip(np.rint(mat / sc[None, :]), -127, 127).astype(np.int8)
        inits.extend([
            numpy_helper.from_array(wq, f"{prefix}_wq"),
            numpy_helper.from_array(sc, f"{prefix}_wsc"),
            numpy_helper.from_array(np.zeros((n_cols,), dtype=np.int8), f"{prefix}_wzp"),
        ])
        nodes.append(helper.make_node(
            "DequantizeLinear", [f"{prefix}_wq", f"{prefix}_wsc", f"{prefix}_wzp"],
            [f"{prefix}_wdq"], axis=1,
        ))
        return f"{prefix}_wdq"

    if group_size > 0 and (k_cols % group_size) == 0:
        n_grps = k_cols // group_size
        sc_gn  = np.zeros((n_grps, n_cols), dtype=np.float32)
        zp_gn  = np.zeros((n_grps, n_cols), dtype=np.int8)
        wq     = np.zeros((k_cols, n_cols), dtype=np.int8)
        for g in range(n_grps):
            blk = mat[g * group_size : (g + 1) * group_size, :]
            sc  = np.maximum(np.max(np.abs(blk), axis=0) / 7.0, 1e-5).astype(np.float32)
            sc_gn[g] = sc
            wq[g * group_size : (g + 1) * group_size] = np.clip(np.rint(blk / sc[None, :]), -8, 7).astype(np.int8)
        inits.extend([
            helper.make_tensor(f"{prefix}_wq", TensorProto.INT4, [k_cols, n_cols], wq.flatten().tolist()),
            numpy_helper.from_array(sc_gn, f"{prefix}_wsc"),
            helper.make_tensor(f"{prefix}_wzp", TensorProto.INT4, [n_grps, n_cols], zp_gn.flatten().tolist()),
        ])
        nodes.append(helper.make_node(
            "DequantizeLinear", [f"{prefix}_wq", f"{prefix}_wsc", f"{prefix}_wzp"],
            [f"{prefix}_wdq"], axis=0, block_size=group_size,
        ))
        return f"{prefix}_wdq"

    sc = np.maximum(np.max(np.abs(mat), axis=0) / 7.0, 1e-5).astype(np.float32)
    wq = np.clip(np.rint(mat / sc[None, :]), -8, 7).astype(np.int8)
    zp = np.zeros((n_cols,), dtype=np.int8)
    inits.extend([
        helper.make_tensor(f"{prefix}_wq", TensorProto.INT4, [k_cols, n_cols], wq.flatten().tolist()),
        numpy_helper.from_array(sc, f"{prefix}_wsc"),
        helper.make_tensor(f"{prefix}_wzp", TensorProto.INT4, [n_cols], zp.flatten().tolist()),
    ])
    nodes.append(helper.make_node(
        "DequantizeLinear", [f"{prefix}_wq", f"{prefix}_wsc", f"{prefix}_wzp"],
        [f"{prefix}_wdq"], axis=1,
    ))
    return f"{prefix}_wdq"


def add_conv_weight_dq_4d(
    nodes: list[onnx.NodeProto],
    inits: list[onnx.TensorProto],
    prefix: str,
    w_oihw_fp: np.ndarray,
    *,
    w_bits: int = 8,
    group_size: int = 0,
) -> str:
    """Export a trained 4D `OIHW` convolution weight tensor as `INT8` or `INT4`."""
    w_fp = np.ascontiguousarray(w_oihw_fp, dtype=np.float32)
    co, ci, _kh, _kw = w_fp.shape
    if w_bits == 8:
        sc = np.maximum(np.max(np.abs(w_fp.reshape(co, -1)), axis=1) / 127.0, 1e-5).astype(np.float32)
        wq = np.clip(np.rint(w_fp / sc[:, None, None, None]), -127, 127).astype(np.int8)
        inits.extend([
            numpy_helper.from_array(wq, f"{prefix}_wq"),
            numpy_helper.from_array(sc, f"{prefix}_wsc"),
            numpy_helper.from_array(np.zeros((co,), dtype=np.int8), f"{prefix}_wzp"),
        ])
        nodes.append(helper.make_node(
            "DequantizeLinear", [f"{prefix}_wq", f"{prefix}_wsc", f"{prefix}_wzp"],
            [f"{prefix}_wdq"], axis=0,
        ))
        return f"{prefix}_wdq"

    if group_size > 0 and ci >= group_size and (ci % group_size) == 0:
        n_blk = ci // group_size
        sc_sh = [co, n_blk, w_fp.shape[2], w_fp.shape[3]]
        sc_4d = np.zeros(sc_sh, dtype=np.float32)
        zp_4d = np.zeros(sc_sh, dtype=np.int8)
        wq    = np.zeros(w_fp.shape, dtype=np.int8)
        for b in range(n_blk):
            sub = w_fp[:, b * group_size : (b + 1) * group_size, :, :]
            sc  = np.maximum(np.max(np.abs(sub), axis=1) / 7.0, 1e-5).astype(np.float32)
            sc_4d[:, b, :, :] = sc
            wq[:, b * group_size : (b + 1) * group_size, :, :] = np.clip(
                np.rint(sub / sc[:, None, :, :]), -8, 7
            ).astype(np.int8)
        inits.extend([
            helper.make_tensor(f"{prefix}_wq", TensorProto.INT4, list(w_fp.shape), wq.flatten().tolist()),
            numpy_helper.from_array(sc_4d, f"{prefix}_wsc"),
            helper.make_tensor(f"{prefix}_wzp", TensorProto.INT4, sc_sh, zp_4d.flatten().tolist()),
        ])
        nodes.append(helper.make_node(
            "DequantizeLinear", [f"{prefix}_wq", f"{prefix}_wsc", f"{prefix}_wzp"],
            [f"{prefix}_wdq"], axis=1, block_size=group_size,
        ))
        return f"{prefix}_wdq"

    sc = np.maximum(np.max(np.abs(w_fp.reshape(co, -1)), axis=1) / 7.0, 1e-5).astype(np.float32)
    wq = np.clip(np.rint(w_fp / sc[:, None, None, None]), -8, 7).astype(np.int8)
    zp = np.zeros((co,), dtype=np.int8)
    inits.extend([
        helper.make_tensor(f"{prefix}_wq", TensorProto.INT4, list(w_fp.shape), wq.flatten().tolist()),
        numpy_helper.from_array(sc, f"{prefix}_wsc"),
        helper.make_tensor(f"{prefix}_wzp", TensorProto.INT4, [co], zp.flatten().tolist()),
    ])
    nodes.append(helper.make_node(
        "DequantizeLinear", [f"{prefix}_wq", f"{prefix}_wsc", f"{prefix}_wzp"],
        [f"{prefix}_wdq"], axis=0,
    ))
    return f"{prefix}_wdq"


def append_trained_proj_or_matmul_nbits(
    nodes: list[onnx.NodeProto],
    inits: list[onnx.TensorProto],
    prefix: str,
    x_name: str,
    w_kn_fp: np.ndarray,
    bias_fp: np.ndarray | None,
    *,
    w_bits: int = 8,
    block_size: int = 16,
    out_sc: float,
    out_zp: int = 0,
) -> str:
    """Export a trained `[K, N]` linear projection as `INT8 MatMul` or `com.microsoft::MatMulNBits` (`W4A8`)."""
    mat = np.ascontiguousarray(w_kn_fp, dtype=np.float32)
    k_cols, n_cols = mat.shape

    if w_bits == 8:
        w_dq = add_weight_dq_2d(nodes, inits, prefix, mat, w_bits=8)
        if bias_fp is not None:
            inits.append(numpy_helper.from_array(np.asarray(bias_fp, dtype=np.float32), f"{prefix}_b"))
            nodes.append(helper.make_node("MatMul", [x_name, w_dq], [f"{prefix}_mm"]))
            nodes.append(helper.make_node("Add", [f"{prefix}_mm", f"{prefix}_b"], [f"{prefix}_raw"]))
        else:
            nodes.append(helper.make_node("MatMul", [x_name, w_dq], [f"{prefix}_raw"]))
        return append_qdq(nodes, inits, f"{prefix}_raw", f"{prefix}_q", out_sc, out_zp)

    # `MatMulNBits` (`UINT4` symmetric around `zp = 8`, `block_size = 16`):
    n_blocks = (k_cols + block_size - 1) // block_size
    w_pad_k  = n_blocks * block_size
    w_nk     = np.zeros((n_cols, w_pad_k), dtype=np.float32)
    w_nk[:, :k_cols] = mat.T

    blk_view = w_nk.reshape(n_cols, n_blocks, block_size)
    scales   = np.maximum(np.max(np.abs(blk_view), axis=2) / 7.0, 1e-5).astype(np.float32)
    w_u4     = np.clip(np.rint(blk_view / scales[:, :, None]) + 8.0, 0.0, 15.0).astype(np.uint8)
    packed_b = pack_int4_nibbles(w_u4, is_uint4=True)

    inits.extend([
        numpy_helper.from_array(packed_b, f"{prefix}_B"),
        numpy_helper.from_array(scales, f"{prefix}_sc"),
    ])
    mm_ins = [x_name, f"{prefix}_B", f"{prefix}_sc"]
    if bias_fp is not None:
        inits.append(numpy_helper.from_array(np.asarray(bias_fp, dtype=np.float32), f"{prefix}_b"))
        mm_ins.extend(["", "", f"{prefix}_b"])
    nodes.append(helper.make_node(
        "MatMulNBits", mm_ins, [f"{prefix}_raw"],
        domain="com.microsoft", K=k_cols, N=n_cols, bits=4, block_size=block_size, name=prefix,
    ))
    return append_qdq(nodes, inits, f"{prefix}_raw", f"{prefix}_q", out_sc, out_zp)


# Fast Vectorized Pure-NumPy Primitives & Optimizers -----------------------------------------------

def conv2d_nchw_fp32(
    x: np.ndarray,
    w_oihw: np.ndarray,
    bias: np.ndarray | None = None,
    stride: int = 1,
    pad: int = 0,
    groups: int = 1,
) -> np.ndarray:
    """Vectorized FP32 `Conv2D` (`NCHW`, supports `groups == 1` and `groups == C` depthwise)."""
    n, c_in, h, w = x.shape
    c_out, ci_g, kh, kw = w_oihw.shape
    oh = (h + 2 * pad - kh) // stride + 1
    ow = (w + 2 * pad - kw) // stride + 1
    x_pad = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode="constant") if pad > 0 else x
    sn, sc, sh, sw = x_pad.strides

    if groups == 1:
        patches = np.lib.stride_tricks.as_strided(
            x_pad,
            shape=(n, oh, ow, c_in, kh, kw),
            strides=(sn, sh * stride, sw * stride, sc, sh, sw),
        )
        cols = np.ascontiguousarray(patches).reshape(n * oh * ow, c_in * kh * kw)
        out  = (cols @ w_oihw.reshape(c_out, -1).T).reshape(n, oh, ow, c_out).transpose(0, 3, 1, 2)
    elif groups == c_in and c_out == c_in and ci_g == 1:
        patches = np.lib.stride_tricks.as_strided(
            x_pad,
            shape=(n, c_in, oh, ow, kh, kw),
            strides=(sn, sc, sh * stride, sw * stride, sh, sw),
        )
        ker = w_oihw[:, 0, :, :][None, :, None, None, :, :]
        out = (patches * ker).sum(axis=(4, 5))
    else:
        raise ValueError(f"Unsupported groups={groups} for c_in={c_in}, c_out={c_out}.")

    if bias is not None:
        out = out + bias[None, :, None, None]
    return out.astype(np.float32)


def maxpool2d_nchw_fp32(x: np.ndarray, kh: int = 2, stride: int = 2, pad: int = 0) -> np.ndarray:
    n, c, h, w = x.shape
    oh = (h + 2 * pad - kh) // stride + 1
    ow = (w + 2 * pad - kh) // stride + 1
    if pad > 0:
        x_pad = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode="constant", constant_values=-1e9)
    else:
        x_pad = x
    sn, sc, sh, sw = x_pad.strides
    patches = np.lib.stride_tricks.as_strided(
        x_pad,
        shape=(n, c, oh, ow, kh, kh),
        strides=(sn, sc, sh * stride, sw * stride, sh, sw),
    )
    return patches.max(axis=(4, 5)).astype(np.float32)


def layernorm_fp32(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var  = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps) * gamma + beta).astype(np.float32)


def rmsnorm_fp32(x: np.ndarray, gamma: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    ms = (x * x).mean(axis=-1, keepdims=True)
    return (x / np.sqrt(ms + eps) * gamma).astype(np.float32)


def gelu_fp32(x: np.ndarray) -> np.ndarray:
    # Exact erf-free tanh approximation / exact erf via Abramowitz-Stegun (max err < 1.5e-7):
    ax = np.abs(x) / math.sqrt(2.0)
    t  = 1.0 / (1.0 + 0.3275911 * ax)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    erf_x = np.sign(x) * (1.0 - poly * np.exp(-(ax * ax)))
    return (0.5 * x * (1.0 + erf_x)).astype(np.float32)


def sigmoid_fp32(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))).astype(np.float32)


def softmax_fp32(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return (e / np.sum(e, axis=axis, keepdims=True)).astype(np.float32)


def fit_ridge_classifier(
    feats: np.ndarray,
    labels: np.ndarray,
    num_classes: int,
    reg: float = 1.5,
    epochs_adam: int = 80,
    lr: float = 0.025,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit `[K, C]` weight & `[C]` bias via L2 Ridge warm-start + Adam cross-entropy refinement."""
    n, k = feats.shape
    targets = -0.15 * np.ones((n, num_classes), dtype=np.float32)
    targets[np.arange(n), labels] = 1.0

    aug = np.concatenate([feats, np.ones((n, 1), dtype=np.float32)], axis=1)
    eye = np.eye(k + 1, dtype=np.float32) * reg
    eye[-1, -1] = 1e-4
    wb  = np.linalg.solve(aug.T @ aug + eye, aug.T @ targets)
    w   = wb[:k].astype(np.float32).copy()
    b   = wb[k].astype(np.float32).copy()

    mw = np.zeros_like(w)
    vw = np.zeros_like(w)
    mb = np.zeros_like(b)
    vb = np.zeros_like(b)
    for t in range(1, epochs_adam + 1):
        logits = feats @ w + b
        probs  = softmax_fp32(logits, axis=1)
        dlog   = probs.copy()
        dlog[np.arange(n), labels] -= 1.0
        dlog  /= float(n)
        gw     = feats.T @ dlog + 1e-4 * w
        gb     = dlog.sum(axis=0)
        mw = 0.9 * mw + 0.1 * gw
        vw = 0.999 * vw + 0.001 * (gw * gw)
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * (gb * gb)
        c1 = 1.0 - (0.9 ** t)
        c2 = 1.0 - (0.999 ** t)
        w -= lr * (mw / c1) / (np.sqrt(vw / c2) + 1e-8)
        b -= lr * (mb / c1) / (np.sqrt(vb / c2) + 1e-8)

    return w.astype(np.float32), b.astype(np.float32)


def make_gabor_rgb_filters(out_c: int, kh: int = 3, seed: int = 101) -> np.ndarray:
    """Construct rich oriented edge, color-opponent, center-surround & He-random `[out_c, 3, kh, kw]` filters."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:kh, 0:kh].astype(np.float32) - (kh - 1) * 0.5
    w = np.zeros((out_c, 3, kh, kh), dtype=np.float32)
    for oc in range(out_c):
        mode = oc % 4
        ang  = (oc / float(max(1, out_c))) * np.pi
        u    = xx * math.cos(ang) + yy * math.sin(ang)
        env  = np.exp(-(xx * xx + yy * yy) / max(1.0, kh * 0.6))
        if mode == 0:
            # Color-opponent mean / low-pass
            c_vec = rng.normal(0.0, 0.55, size=(3,)).astype(np.float32)
            w[oc] = c_vec[:, None, None] * (env / np.sum(env))
        elif mode == 1:
            # Oriented edge detector
            c_vec = rng.normal(0.0, 0.60, size=(3,)).astype(np.float32)
            g = u * env
            g = g / (np.linalg.norm(g) + 1e-6)
            w[oc] = c_vec[:, None, None] * g[None, :, :]
        elif mode == 2:
            # Oriented bar / Gabor cosine
            c_vec = rng.normal(0.0, 0.60, size=(3,)).astype(np.float32)
            g = np.cos(1.8 * u) * env
            g -= g.mean()
            g = g / (np.linalg.norm(g) + 1e-6)
            w[oc] = c_vec[:, None, None] * g[None, :, :]
        else:
            w[oc] = rng.normal(0.0, math.sqrt(2.0 / (3 * kh * kh)), size=(3, kh, kh)).astype(np.float32)
    return w


# Accuracy & Cosine Similarity Metrics -------------------------------------------------------------

def compute_accuracy_metrics(
    *,
    task_type: str,
    fp32_outputs: np.ndarray,
    dequant_outputs: np.ndarray,
    labels: np.ndarray,
) -> dict[str, float | None]:
    """Compute unified task accuracy (`Top-1` or `Pixel IoU`) + `Cosine` & `MaxDiff` vs FP32."""
    n = fp32_outputs.shape[0]
    if task_type == "segmentation" and fp32_outputs.ndim == 4:
        fp_aligned = np.ascontiguousarray(fp32_outputs.transpose(0, 2, 3, 1))
    else:
        fp_aligned = fp32_outputs
    fp_flat = fp_aligned.reshape(n, -1).astype(np.float64)
    dq_flat = dequant_outputs.reshape(n, -1).astype(np.float64)

    dots  = np.sum(fp_flat * dq_flat, axis=1)
    norms = np.maximum(np.linalg.norm(fp_flat, axis=1) * np.linalg.norm(dq_flat, axis=1), 1e-12)
    cos_mean = float(np.mean(dots / norms))
    max_diff = float(np.max(np.abs(fp_flat - dq_flat)))

    if task_type == "segmentation":
        # `fp32_outputs`: `[N, 2, H, W]` (NCHW) vs `dequant_outputs`: `[N, H, W, 2]` (NHWC) or `[N, 2*H*W]`
        h, w = labels.shape[1], labels.shape[2]
        fp_pred = fp32_outputs.reshape(n, 2, h, w).argmax(axis=1)
        dq_nhwc = dequant_outputs.reshape(n, h, w, 2)
        dq_pred = dq_nhwc.argmax(axis=-1)
        gt      = labels.astype(np.int64)

        fp_pix_acc = float(np.mean(fp_pred == gt))
        dq_pix_acc = float(np.mean(dq_pred == gt))
        inter_fp   = float(np.sum((fp_pred == 1) & (gt == 1)))
        union_fp   = float(np.sum((fp_pred == 1) | (gt == 1)))
        inter_dq   = float(np.sum((dq_pred == 1) & (gt == 1)))
        union_dq   = float(np.sum((dq_pred == 1) | (gt == 1)))
        fp_iou     = inter_fp / max(union_fp, 1.0)
        dq_iou     = inter_dq / max(union_dq, 1.0)
        agree      = float(np.mean(fp_pred == dq_pred))
        return {
            "metric_name":            "pixel_iou",
            "fp32_top1_or_iou":       round(fp_iou, 4),
            "quant_top1_or_iou":      round(dq_iou, 4),
            "fp32_pixel_acc":         round(fp_pix_acc, 4),
            "quant_pixel_acc":        round(dq_pix_acc, 4),
            "agreement_vs_fp32":      round(agree, 4),
            "cosine_vs_fp32":         round(cos_mean, 5),
            "max_abs_dequant_diff":   round(max_diff, 5),
        }

    fp_pred = fp_flat.argmax(axis=1)
    dq_pred = dq_flat.argmax(axis=1)
    gt      = labels.reshape(-1).astype(np.int64)
    return {
        "metric_name":          "top1_acc",
        "fp32_top1_or_iou":     round(float(np.mean(fp_pred == gt)), 4),
        "quant_top1_or_iou":    round(float(np.mean(dq_pred == gt)), 4),
        "agreement_vs_fp32":    round(float(np.mean(fp_pred == dq_pred)), 4),
        "cosine_vs_fp32":       round(cos_mean, 5),
        "max_abs_dequant_diff": round(max_diff, 5),
    }
