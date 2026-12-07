#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Multi-Level Real Model & Real Dataset Benchmark Zoo (`bench.models.zoo`, Levels 1–3)."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from litexnn.bench.models.datasets import (
    load_or_build_mnist_dataset,
    load_or_build_sequence_dataset,
    load_or_build_vision16_dataset,
    resolve_cache_dir,
)
from litexnn.bench.models.trainers import (
    add_conv_weight_dq_4d,
    add_weight_dq_2d,
    append_qdq,
    append_trained_proj_or_matmul_nbits,
    calibrate_asymmetric_int8,
    conv2d_nchw_fp32,
    fit_ridge_classifier,
    gelu_fp32,
    layernorm_fp32,
    make_gabor_rgb_filters,
    maxpool2d_nchw_fp32,
    rmsnorm_fp32,
    sigmoid_fp32,
    softmax_fp32,
)
from litexnn.common import HWFeature, HardwareConfig
from litexnn.compiler.frontend_onnx import (
    quantize_input_nchw_to_nhwc,
    quantize_input_sequence,
)
from litexnn.compiler.packer import compile_onnx_to_package, compute_layer_ops


CACHE_SCHEMA_VERSION = "v3_p1_1_r4"


@dataclass
class RealModelArtifact:
    """Self-contained trained/calibrated quantized ONNX model + test set + FP32 reference."""
    model_id:          str
    level:             int
    family:            str
    task_type:         str   # `"classification"` or `"segmentation"` or `"sequence_cls"`
    precision:         str   # `"INT8"` or `"W4A8"`
    min_features:      HWFeature
    description:       str
    onnx_path:         Path
    inputs_fp32:       np.ndarray
    labels:            np.ndarray
    fp32_ref_outputs:  np.ndarray
    is_sequence_input: bool = False
    extra_meta:        dict[str, Any] = field(default_factory=dict)

    def quantize_inputs(self, in_scale: float, in_zp: int, num_samples: int | None = None) -> np.ndarray:
        xs = self.inputs_fp32 if num_samples is None else self.inputs_fp32[:num_samples]
        rows = []
        for i in range(xs.shape[0]):
            if self.is_sequence_input:
                q = quantize_input_sequence(xs[i : i + 1], in_scale, in_zp).reshape(-1)
            else:
                q = quantize_input_nchw_to_nhwc(xs[i : i + 1], in_scale, in_zp).reshape(-1)
            rows.append(q)
        return np.stack(rows, axis=0)


# Catalog Metadata ---------------------------------------------------------------------------------

MODEL_ZOO_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "model_id":     "l1_mnist_mlp_int8",
        "level":        1,
        "family":       "MLP",
        "precision":    "INT8",
        "task_type":    "classification",
        "min_features": HWFeature.CORE_BASE,
        "description":  "Trained MNIST 28x28 MLP (784 -> 64 -> 10, INT8 per-channel QDQ)",
    },
    {
        "model_id":     "l1_mnist_mlp_w4a8",
        "level":        1,
        "family":       "MLP",
        "precision":    "W4A8",
        "task_type":    "classification",
        "min_features": HWFeature.LOWBIT,
        "description":  "Trained MNIST 28x28 MLP (784 -> 64 -> 10, W4A8 INT4 group=32)",
    },
    {
        "model_id":     "l1_mnist_lenet_int8",
        "level":        1,
        "family":       "LeNet-CNN",
        "precision":    "INT8",
        "task_type":    "classification",
        "min_features": HWFeature.CNN,
        "description":  "Trained MNIST LeNet CNN (Conv3x3 1->8->16 + MaxPool + FC 784->32->10, INT8)",
    },
    {
        "model_id":     "l1_mnist_lenet_w4a8",
        "level":        1,
        "family":       "LeNet-CNN",
        "precision":    "W4A8",
        "task_type":    "classification",
        "min_features": HWFeature.CNN | HWFeature.LOWBIT,
        "description":  "Trained MNIST LeNet CNN (W4A8 INT4 Conv2 + FC1 group=16 + FC2)",
    },
    {
        "model_id":     "l2_resnet8_cifar_int8",
        "level":        2,
        "family":       "ResNet-8",
        "precision":    "INT8",
        "task_type":    "classification",
        "min_features": HWFeature.CNN,
        "description":  "Trained ResNet-8 (16x16x3 -> ResBlock16 -> ResBlock32 s=2 -> GAP -> FC8, INT8)",
    },
    {
        "model_id":     "l2_mobilenetv2_int8",
        "level":        2,
        "family":       "MobileNetV2",
        "precision":    "INT8",
        "task_type":    "classification",
        "min_features": HWFeature.CNN,
        "description":  "Trained MobileNetV2 (Inverted Residual 1x1 -> DWConv3x3 -> 1x1 + ReLU6, INT8)",
    },
    {
        "model_id":     "l2_sppf_unet_seg_int8",
        "level":        2,
        "family":       "SPPF-UNet",
        "precision":    "INT8",
        "task_type":    "segmentation",
        "min_features": HWFeature.CNN,
        "description":  "Trained SPPF + UNet Multi-Scale Segmentation Head ([1,3,16,16] -> [1,2,16,16], INT8)",
    },
    {
        "model_id":     "l3_tinyllm_int8",
        "level":        3,
        "family":       "TinyLLM",
        "precision":    "INT8",
        "task_type":    "sequence_cls",
        "min_features": HWFeature.SEQ_TF,
        "description":  "Trained Micro Transformer / TinyLLM (RMSNorm + MHSA + SwiGLU + LM Head, INT8)",
    },
    {
        "model_id":     "l3_tinyllm_w4a8_grp",
        "level":        3,
        "family":       "TinyLLM",
        "precision":    "W4A8",
        "task_type":    "sequence_cls",
        "min_features": HWFeature.SEQ_TF | HWFeature.LOWBIT,
        "description":  "Trained Micro Transformer / TinyLLM (W4A8 Group-Quant g=16 + MatMulNBits)",
    },
    {
        "model_id":     "l3_vit_patch_int8",
        "level":        3,
        "family":       "ViT-Tiny",
        "precision":    "INT8",
        "task_type":    "classification",
        "min_features": HWFeature.VIT,
        "description":  "Trained ViT-Tiny Patch Classifier (Conv4x4 s=4 + LayerNorm + MHSA + GELU MLP, INT8)",
    },
)


def list_zoo_models(levels: list[int] | tuple[int, ...] | None = None) -> list[dict[str, Any]]:
    lvl_set = set(levels) if levels is not None else {1, 2, 3}
    return [dict(m) for m in MODEL_ZOO_CATALOG if int(m["level"]) in lvl_set]


# Level 1 Builders (MNIST MLP & LeNet CNN — INT8 & W4A8) -------------------------------------------

def _get_or_train_mnist_mlp_weights(cache_dir: Path, mnist_ds: dict[str, Any]) -> dict[str, np.ndarray]:
    wt_path = cache_dir / f"weights_l1_mnist_mlp_{CACHE_SCHEMA_VERSION}.npz"
    if wt_path.is_file():
        d = np.load(wt_path)
        return {k: d[k] for k in d.files}

    rng = np.random.default_rng(101)
    x_tr = mnist_ds["x_train"].reshape(-1, 784)
    y_tr = mnist_ds["y_train"]
    n    = x_tr.shape[0]

    w1 = rng.normal(0.0, math.sqrt(2.0 / 784), size=(784, 64)).astype(np.float32)
    b1 = np.zeros((64,), dtype=np.float32)
    w2 = rng.normal(0.0, math.sqrt(2.0 / 64), size=(64, 10)).astype(np.float32)
    b2 = np.zeros((10,), dtype=np.float32)

    mw1, vw1 = np.zeros_like(w1), np.zeros_like(w1)
    mb1, vb1 = np.zeros_like(b1), np.zeros_like(b1)
    mw2, vw2 = np.zeros_like(w2), np.zeros_like(w2)
    mb2, vb2 = np.zeros_like(b2), np.zeros_like(b2)
    t = 0
    lr = 4e-3
    for _ep in range(10):
        perm = rng.permutation(n)
        for s in range(0, n, 64):
            t += 1
            idx = perm[s : s + 64]
            xb, yb = x_tr[idx], y_tr[idx]
            z1 = xb @ w1 + b1
            a1 = np.maximum(z1, 0.0)
            lg = a1 @ w2 + b2
            pr = softmax_fp32(lg, axis=1)
            dl = pr.copy()
            dl[np.arange(len(idx)), yb] -= 1.0
            dl /= float(len(idx))
            gw2 = a1.T @ dl
            gb2 = dl.sum(axis=0)
            dz1 = (dl @ w2.T) * (z1 > 0.0)
            gw1 = xb.T @ dz1
            gb1 = dz1.sum(axis=0)
            for p, g, m, v in ((w1, gw1, mw1, vw1), (b1, gb1, mb1, vb1), (w2, gw2, mw2, vw2), (b2, gb2, mb2, vb2)):
                m[:] = 0.9 * m + 0.1 * g
                v[:] = 0.999 * v + 0.001 * (g * g)
                p -= lr * (m / (1.0 - 0.9 ** t)) / (np.sqrt(v / (1.0 - 0.999 ** t)) + 1e-8)

    np.savez_compressed(wt_path, w1=w1, b1=b1, w2=w2, b2=b2)
    return {"w1": w1, "b1": b1, "w2": w2, "b2": b2}


def _build_l1_mnist_mlp(cache_dir: Path, w4: bool, mnist_dir: Path | None = None) -> tuple[onnx.ModelProto, np.ndarray, np.ndarray, np.ndarray]:
    ds  = load_or_build_mnist_dataset(cache_dir=cache_dir, mnist_dir=mnist_dir)
    wts = _get_or_train_mnist_mlp_weights(cache_dir, ds)

    x_cal = ds["x_train"][:160]
    x_te  = ds["x_test"]
    y_te  = ds["y_test"]

    a1_cal = np.maximum(x_cal.reshape(-1, 784) @ wts["w1"] + wts["b1"], 0.0)
    lg_cal = a1_cal @ wts["w2"] + wts["b2"]
    fp_te  = np.maximum(x_te.reshape(-1, 784) @ wts["w1"] + wts["b1"], 0.0) @ wts["w2"] + wts["b2"]

    sc_in, zp_in = calibrate_asymmetric_int8(x_cal)
    sc_a1, zp_a1 = calibrate_asymmetric_int8(a1_cal)
    sc_out, zp_out = calibrate_asymmetric_int8(lg_cal, symmetric=True)

    ns, ins = [], []
    x0 = append_qdq(ns, ins, "X", "in0", sc_in, zp_in)
    ns.append(helper.make_node("Flatten", [x0], ["flat"], axis=1))
    w1_dq = add_weight_dq_2d(ns, ins, "fc1", wts["w1"], w_bits=(4 if w4 else 8), group_size=(32 if w4 else 0))
    ins.append(numpy_helper.from_array(wts["b1"], "fc1_b"))
    ns.extend([
        helper.make_node("MatMul", ["flat", w1_dq], ["fc1_mm"]),
        helper.make_node("Add", ["fc1_mm", "fc1_b"], ["fc1_raw"]),
        helper.make_node("Relu", ["fc1_raw"], ["fc1_r"]),
    ])
    a1_q = append_qdq(ns, ins, "fc1_r", "a1", sc_a1, zp_a1)
    w2_dq = add_weight_dq_2d(ns, ins, "fc2", wts["w2"], w_bits=(4 if w4 else 8), group_size=0)
    ins.append(numpy_helper.from_array(wts["b2"], "fc2_b"))
    ns.extend([
        helper.make_node("MatMul", [a1_q, w2_dq], ["fc2_mm"]),
        helper.make_node("Add", ["fc2_mm", "fc2_b"], ["fc2_raw"]),
    ])
    yout = append_qdq(ns, ins, "fc2_raw", "yout", sc_out, zp_out)
    ns.append(helper.make_node("Identity", [yout], ["Y"]))

    proto = helper.make_model(
        helper.make_graph(
            ns,
            f"l1_mnist_mlp_{'w4a8' if w4 else 'int8'}",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 1, 28, 28])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 10])],
            ins,
        ),
        opset_imports=[helper.make_opsetid("", 21)],
        ir_version=10,
    )
    return proto, x_te, y_te, fp_te.astype(np.float32)


def _get_or_train_mnist_lenet_weights(cache_dir: Path, mnist_ds: dict[str, Any]) -> dict[str, np.ndarray]:
    wt_path = cache_dir / f"weights_l1_mnist_lenet_{CACHE_SCHEMA_VERSION}.npz"
    if wt_path.is_file():
        d = np.load(wt_path)
        return {k: d[k] for k in d.files}

    from litexnn.examples.mnist_int8.train_export import _train_cnn
    fp_model = _train_cnn(mnist_ds["x_train"], mnist_ds["y_train"], epochs=6, batch_size=64, seed=42)
    init_map = {t.name: numpy_helper.to_array(t) for t in fp_model.graph.initializer}

    # Fold BatchNormalization (`conv -> bn`) into exact FP32 `(w_fold, b_fold)`:
    def _fold_bn(w_c: np.ndarray, b_c: np.ndarray, g: np.ndarray, b: np.ndarray, m: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        scale = g / np.sqrt(v + 1e-5)
        wf = (w_c * scale[:, None, None, None]).astype(np.float32)
        bf = ((b_c - m) * scale + b).astype(np.float32)
        return wf, bf

    c1_w, c1_b = _fold_bn(
        init_map["conv1_w"], init_map["conv1_b"],
        init_map["bn1_scale"], init_map["bn1_bias"], init_map["bn1_mean"], init_map["bn1_var"],
    )
    c2_w, c2_b = _fold_bn(
        init_map["conv2_w"], init_map["conv2_b"],
        init_map["bn2_scale"], init_map["bn2_bias"], init_map["bn2_mean"], init_map["bn2_var"],
    )
    # Note: ONNX `Flatten` after NCHW `[1, 16, 7, 7]` vs NHWC in LiteXNN:
    # `LiteXNN`'s ONNX frontend permutes `Gemm` / `MatMul` weights after `Flatten` automatically when
    # the preceding tensor is 4D NCHW! Keep standard NCHW `[784, 32]` weight order for ONNX!
    fc1_w = np.ascontiguousarray(init_map["fc1_w"].T, dtype=np.float32)
    fc1_b = init_map["fc1_b"].astype(np.float32)
    fc2_w = np.ascontiguousarray(init_map["fc2_w"].T, dtype=np.float32)
    fc2_b = init_map["fc2_b"].astype(np.float32)

    np.savez_compressed(
        wt_path, c1_w=c1_w, c1_b=c1_b, c2_w=c2_w, c2_b=c2_b,
        fc1_w=fc1_w, fc1_b=fc1_b, fc2_w=fc2_w, fc2_b=fc2_b,
    )
    return {
        "c1_w": c1_w, "c1_b": c1_b, "c2_w": c2_w, "c2_b": c2_b,
        "fc1_w": fc1_w, "fc1_b": fc1_b, "fc2_w": fc2_w, "fc2_b": fc2_b,
    }


def _eval_lenet_fp32(x: np.ndarray, wts: dict[str, np.ndarray]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    a1 = np.maximum(conv2d_nchw_fp32(x, wts["c1_w"], wts["c1_b"], stride=1, pad=1), 0.0)
    p1 = maxpool2d_nchw_fp32(a1, kh=2, stride=2)
    a2 = np.maximum(conv2d_nchw_fp32(p1, wts["c2_w"], wts["c2_b"], stride=1, pad=1), 0.0)
    p2 = maxpool2d_nchw_fp32(a2, kh=2, stride=2)
    f1 = np.maximum(p2.reshape(x.shape[0], -1) @ wts["fc1_w"] + wts["fc1_b"], 0.0)
    lg = f1 @ wts["fc2_w"] + wts["fc2_b"]
    return lg.astype(np.float32), {"a1": a1, "p1": p1, "a2": a2, "p2": p2, "f1": f1, "lg": lg}


def _build_l1_mnist_lenet(cache_dir: Path, w4: bool, mnist_dir: Path | None = None) -> tuple[onnx.ModelProto, np.ndarray, np.ndarray, np.ndarray]:
    ds  = load_or_build_mnist_dataset(cache_dir=cache_dir, mnist_dir=mnist_dir)
    wts = _get_or_train_mnist_lenet_weights(cache_dir, ds)

    x_cal = ds["x_train"][:128]
    _, acts = _eval_lenet_fp32(x_cal, wts)
    fp_te, _ = _eval_lenet_fp32(ds["x_test"], wts)

    sc_in, zp_in   = calibrate_asymmetric_int8(x_cal)
    sc_a1, zp_a1   = calibrate_asymmetric_int8(acts["a1"])
    sc_a2, zp_a2   = calibrate_asymmetric_int8(acts["a2"])
    sc_f1, zp_f1   = calibrate_asymmetric_int8(acts["f1"])
    sc_out, zp_out = calibrate_asymmetric_int8(acts["lg"], symmetric=True)

    ns, ins = [], []
    x0 = append_qdq(ns, ins, "X", "in0", sc_in, zp_in)

    w_c1 = add_conv_weight_dq_4d(ns, ins, "c1", wts["c1_w"], w_bits=8)
    ins.append(numpy_helper.from_array(wts["c1_b"], "c1_b"))
    ns.extend([
        helper.make_node("Conv", [x0, w_c1, "c1_b"], ["c1_raw"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["c1_raw"], ["c1_r"]),
    ])
    a1_q = append_qdq(ns, ins, "c1_r", "a1", sc_a1, zp_a1)
    ns.append(helper.make_node("MaxPool", [a1_q], ["p1_raw"], kernel_shape=[2, 2], strides=[2, 2]))
    p1_q = append_qdq(ns, ins, "p1_raw", "p1", sc_a1, zp_a1)

    w_c2 = add_conv_weight_dq_4d(ns, ins, "c2", wts["c2_w"], w_bits=(4 if w4 else 8))
    ins.append(numpy_helper.from_array(wts["c2_b"], "c2_b"))
    ns.extend([
        helper.make_node("Conv", [p1_q, w_c2, "c2_b"], ["c2_raw"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["c2_raw"], ["c2_r"]),
    ])
    a2_q = append_qdq(ns, ins, "c2_r", "a2", sc_a2, zp_a2)
    ns.append(helper.make_node("MaxPool", [a2_q], ["p2_raw"], kernel_shape=[2, 2], strides=[2, 2]))
    p2_q = append_qdq(ns, ins, "p2_raw", "p2", sc_a2, zp_a2)

    ns.append(helper.make_node("Flatten", [p2_q], ["flat"], axis=1))
    # Note: when `Flatten` feeds `MatMul` with 4B weights vs 8B weights, check how `frontend_onnx`
    # handles NCHW->NHWC flatten permutation on `fc1_w` (`[784, 32]`): `Gemm` / `MatMul` permutes
    # `[16, 7, 7]` -> `[7, 7, 16]`, so `group_size=16` aligns cleanly with `784 = 49 * 16`!
    w_fc1 = add_weight_dq_2d(ns, ins, "fc1", wts["fc1_w"], w_bits=(4 if w4 else 8), group_size=(16 if w4 else 0))
    ins.append(numpy_helper.from_array(wts["fc1_b"], "fc1_b"))
    ns.extend([
        helper.make_node("MatMul", ["flat", w_fc1], ["fc1_mm"]),
        helper.make_node("Add", ["fc1_mm", "fc1_b"], ["fc1_raw"]),
        helper.make_node("Relu", ["fc1_raw"], ["fc1_r"]),
    ])
    f1_q = append_qdq(ns, ins, "fc1_r", "f1", sc_f1, zp_f1)

    w_fc2 = add_weight_dq_2d(ns, ins, "fc2", wts["fc2_w"], w_bits=(4 if w4 else 8), group_size=0)
    ins.append(numpy_helper.from_array(wts["fc2_b"], "fc2_b"))
    ns.extend([
        helper.make_node("MatMul", [f1_q, w_fc2], ["fc2_mm"]),
        helper.make_node("Add", ["fc2_mm", "fc2_b"], ["fc2_raw"]),
    ])
    yout = append_qdq(ns, ins, "fc2_raw", "yout", sc_out, zp_out)
    ns.append(helper.make_node("Identity", [yout], ["Y"]))

    proto = helper.make_model(
        helper.make_graph(
            ns,
            f"l1_mnist_lenet_{'w4a8' if w4 else 'int8'}",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 1, 28, 28])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 10])],
            ins,
        ),
        opset_imports=[helper.make_opsetid("", 21)],
        ir_version=10,
    )
    return proto, ds["x_test"], ds["y_test"], fp_te


# Level 2 Builders (ResNet-8, MobileNetV2, SPPF+UNet Segmentation Head) ----------------------------

def _build_l2_resnet8(cache_dir: Path) -> tuple[onnx.ModelProto, np.ndarray, np.ndarray, np.ndarray]:
    ds  = load_or_build_vision16_dataset(cache_dir=cache_dir)
    rng = np.random.default_rng(2101)

    w_stem = make_gabor_rgb_filters(16, kh=3, seed=2102)
    b_stem = np.full((16,), 0.05, dtype=np.float32)
    w_r1a  = rng.normal(0.0, math.sqrt(2.0 / (16 * 9)) * 0.55, size=(16, 16, 3, 3)).astype(np.float32)
    w_r1b  = rng.normal(0.0, math.sqrt(2.0 / (16 * 9)) * 0.45, size=(16, 16, 3, 3)).astype(np.float32)
    w_ds   = rng.normal(0.0, math.sqrt(2.0 / (16 * 9)) * 0.65, size=(32, 16, 3, 3)).astype(np.float32)
    w_r2b  = rng.normal(0.0, math.sqrt(2.0 / (32 * 9)) * 0.45, size=(32, 32, 3, 3)).astype(np.float32)
    w_sk   = rng.normal(0.0, math.sqrt(2.0 / 16) * 0.70, size=(32, 16, 1, 1)).astype(np.float32)

    def _backbone(x: np.ndarray) -> dict[str, np.ndarray]:
        s0   = np.maximum(conv2d_nchw_fp32(x, w_stem, b_stem, stride=1, pad=1), 0.0)
        r1a  = np.maximum(conv2d_nchw_fp32(s0, w_r1a, None, stride=1, pad=1), 0.0)
        r1b  = conv2d_nchw_fp32(r1a, w_r1b, None, stride=1, pad=1)
        x1   = np.maximum(s0 + r1b, 0.0)
        ds_a = np.maximum(conv2d_nchw_fp32(x1, w_ds, None, stride=2, pad=1), 0.0)
        r2b  = conv2d_nchw_fp32(ds_a, w_r2b, None, stride=1, pad=1)
        sk   = conv2d_nchw_fp32(x1, w_sk, None, stride=2, pad=0)
        x2   = np.maximum(sk + r2b, 0.0)
        gap  = x2.mean(axis=(2, 3))
        return {"s0": s0, "r1a": r1a, "r1b": r1b, "x1": x1, "ds_a": ds_a, "r2b": r2b, "sk": sk, "x2": x2, "gap": gap}

    tr_acts = _backbone(ds["x_train"])
    w_fc, b_fc = fit_ridge_classifier(tr_acts["gap"], ds["y_train"], num_classes=8, reg=0.8, epochs_adam=120, lr=0.03)

    cal_acts = _backbone(ds["x_train"][:128])
    cal_lg   = cal_acts["gap"] @ w_fc + b_fc
    te_acts  = _backbone(ds["x_test"])
    fp_te    = (te_acts["gap"] @ w_fc + b_fc).astype(np.float32)

    ns, ins = [], []
    x0    = append_qdq(ns, ins, "X", "in0", *calibrate_asymmetric_int8(ds["x_train"][:128], symmetric=True))
    w0_dq = add_conv_weight_dq_4d(ns, ins, "stem", w_stem)
    ins.append(numpy_helper.from_array(b_stem, "stem_b"))
    ns.extend([
        helper.make_node("Conv", [x0, w0_dq, "stem_b"], ["st_raw"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["st_raw"], ["st_r"]),
    ])
    s0 = append_qdq(ns, ins, "st_r", "s0", *calibrate_asymmetric_int8(cal_acts["s0"]))

    w1a_dq = add_conv_weight_dq_4d(ns, ins, "r1a", w_r1a)
    w1b_dq = add_conv_weight_dq_4d(ns, ins, "r1b", w_r1b)
    ns.extend([
        helper.make_node("Conv", [s0, w1a_dq], ["r1a_raw"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["r1a_raw"], ["r1a_r"]),
    ])
    r1a = append_qdq(ns, ins, "r1a_r", "r1a", *calibrate_asymmetric_int8(cal_acts["r1a"]))
    ns.append(helper.make_node("Conv", [r1a, w1b_dq], ["r1b_raw"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]))
    r1b = append_qdq(ns, ins, "r1b_raw", "r1b", *calibrate_asymmetric_int8(cal_acts["r1b"], symmetric=True))
    ns.extend([
        helper.make_node("Add", [s0, r1b], ["res1_raw"]),
        helper.make_node("Relu", ["res1_raw"], ["res1_r"]),
    ])
    x1 = append_qdq(ns, ins, "res1_r", "x1", *calibrate_asymmetric_int8(cal_acts["x1"]))

    wds_dq  = add_conv_weight_dq_4d(ns, ins, "ds", w_ds)
    wr2b_dq = add_conv_weight_dq_4d(ns, ins, "r2b", w_r2b)
    wsk_dq  = add_conv_weight_dq_4d(ns, ins, "sk", w_sk)
    ns.extend([
        helper.make_node("Conv", [x1, wds_dq], ["ds_raw"], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["ds_raw"], ["ds_r"]),
    ])
    ds_q = append_qdq(ns, ins, "ds_r", "ds_q", *calibrate_asymmetric_int8(cal_acts["ds_a"]))
    ns.append(helper.make_node("Conv", [ds_q, wr2b_dq], ["r2b_raw"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]))
    r2b_q = append_qdq(ns, ins, "r2b_raw", "r2b_q", *calibrate_asymmetric_int8(cal_acts["r2b"], symmetric=True))
    ns.append(helper.make_node("Conv", [x1, wsk_dq], ["sk_raw"], kernel_shape=[1, 1], strides=[2, 2]))
    sk_q = append_qdq(ns, ins, "sk_raw", "sk_q", *calibrate_asymmetric_int8(cal_acts["sk"], symmetric=True))
    ns.extend([
        helper.make_node("Add", [sk_q, r2b_q], ["res2_raw"]),
        helper.make_node("Relu", ["res2_raw"], ["res2_r"]),
    ])
    x2 = append_qdq(ns, ins, "res2_r", "x2", *calibrate_asymmetric_int8(cal_acts["x2"]))

    ns.append(helper.make_node("GlobalAveragePool", [x2], ["gap_raw"]))
    gap_q = append_qdq(ns, ins, "gap_raw", "gap_q", *calibrate_asymmetric_int8(cal_acts["gap"]))
    ns.append(helper.make_node("Flatten", [gap_q], ["flat"], axis=1))
    wfc_dq = add_weight_dq_2d(ns, ins, "fc", w_fc)
    ins.append(numpy_helper.from_array(b_fc, "fc_b"))
    ns.extend([
        helper.make_node("MatMul", ["flat", wfc_dq], ["fc_mm"]),
        helper.make_node("Add", ["fc_mm", "fc_b"], ["fc_raw"]),
    ])
    yout = append_qdq(ns, ins, "fc_raw", "yout", *calibrate_asymmetric_int8(cal_lg, symmetric=True))
    ns.append(helper.make_node("Identity", [yout], ["Y"]))

    proto = helper.make_model(
        helper.make_graph(
            ns, "l2_resnet8_cifar_int8",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 3, 16, 16])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 8])],
            ins,
        ),
        opset_imports=[helper.make_opsetid("", 21)],
        ir_version=10,
    )
    return proto, ds["x_test"], ds["y_test"], fp_te


def _build_l2_mobilenetv2(cache_dir: Path) -> tuple[onnx.ModelProto, np.ndarray, np.ndarray, np.ndarray]:
    ds  = load_or_build_vision16_dataset(cache_dir=cache_dir)
    rng = np.random.default_rng(2201)

    w_st   = make_gabor_rgb_filters(16, kh=3, seed=2202)
    b_st   = np.full((16,), 0.15, dtype=np.float32)
    w_ex1  = rng.normal(0.0, math.sqrt(2.0 / 16) * 0.70, size=(32, 16, 1, 1)).astype(np.float32)
    w_dw1  = rng.normal(0.0, math.sqrt(2.0 / 9)  * 0.65, size=(32, 1, 3, 3)).astype(np.float32)
    w_pj1  = rng.normal(0.0, math.sqrt(2.0 / 32) * 0.50, size=(16, 32, 1, 1)).astype(np.float32)
    w_ex2  = rng.normal(0.0, math.sqrt(2.0 / 16) * 0.70, size=(48, 16, 1, 1)).astype(np.float32)
    w_dw2  = rng.normal(0.0, math.sqrt(2.0 / 9)  * 0.65, size=(48, 1, 3, 3)).astype(np.float32)
    w_pj2  = rng.normal(0.0, math.sqrt(2.0 / 48) * 0.65, size=(32, 48, 1, 1)).astype(np.float32)

    def _relu6(v: np.ndarray) -> np.ndarray:
        return np.clip(v, 0.0, 6.0).astype(np.float32)

    def _backbone(x: np.ndarray) -> dict[str, np.ndarray]:
        s0  = _relu6(conv2d_nchw_fp32(x, w_st, b_st, stride=1, pad=1))
        e1  = _relu6(conv2d_nchw_fp32(s0, w_ex1))
        d1  = _relu6(conv2d_nchw_fp32(e1, w_dw1, stride=1, pad=1, groups=32))
        p1  = conv2d_nchw_fp32(d1, w_pj1)
        r1  = s0 + p1
        e2  = _relu6(conv2d_nchw_fp32(r1, w_ex2))
        d2  = _relu6(conv2d_nchw_fp32(e2, w_dw2, stride=2, pad=1, groups=48))
        p2  = _relu6(conv2d_nchw_fp32(d2, w_pj2))
        gap = p2.mean(axis=(2, 3))
        return {"s0": s0, "e1": e1, "d1": d1, "p1": p1, "r1": r1, "e2": e2, "d2": d2, "p2": p2, "gap": gap}

    tr_acts    = _backbone(ds["x_train"])
    w_fc, b_fc = fit_ridge_classifier(tr_acts["gap"], ds["y_train"], num_classes=8, reg=0.8, epochs_adam=120, lr=0.03)
    cal_acts   = _backbone(ds["x_train"][:128])
    cal_lg     = cal_acts["gap"] @ w_fc + b_fc
    fp_te      = (_backbone(ds["x_test"])["gap"] @ w_fc + b_fc).astype(np.float32)

    ns, ins = [], [
        numpy_helper.from_array(np.array(0.0, dtype=np.float32), "c0"),
        numpy_helper.from_array(np.array(6.0, dtype=np.float32), "c6"),
    ]
    x0 = append_qdq(ns, ins, "X", "in0", *calibrate_asymmetric_int8(ds["x_train"][:128], symmetric=True))

    wst_dq = add_conv_weight_dq_4d(ns, ins, "st", w_st)
    ins.append(numpy_helper.from_array(b_st, "st_b"))
    ns.extend([
        helper.make_node("Conv", [x0, wst_dq, "st_b"], ["st_raw"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("Clip", ["st_raw", "c0", "c6"], ["st_c"]),
    ])
    s0 = append_qdq(ns, ins, "st_c", "s0", *calibrate_asymmetric_int8(cal_acts["s0"]))

    wex1_dq = add_conv_weight_dq_4d(ns, ins, "ex1", w_ex1)
    wdw1_dq = add_conv_weight_dq_4d(ns, ins, "dw1", w_dw1)
    wpj1_dq = add_conv_weight_dq_4d(ns, ins, "pj1", w_pj1)
    ns.extend([
        helper.make_node("Conv", [s0, wex1_dq], ["e1_raw"], kernel_shape=[1, 1]),
        helper.make_node("Clip", ["e1_raw", "c0", "c6"], ["e1_c"]),
    ])
    e1 = append_qdq(ns, ins, "e1_c", "e1", *calibrate_asymmetric_int8(cal_acts["e1"]))
    ns.extend([
        helper.make_node("Conv", [e1, wdw1_dq], ["d1_raw"], kernel_shape=[3, 3], pads=[1, 1, 1, 1], group=32),
        helper.make_node("Clip", ["d1_raw", "c0", "c6"], ["d1_c"]),
    ])
    d1 = append_qdq(ns, ins, "d1_c", "d1", *calibrate_asymmetric_int8(cal_acts["d1"]))
    ns.append(helper.make_node("Conv", [d1, wpj1_dq], ["p1_raw"], kernel_shape=[1, 1]))
    p1 = append_qdq(ns, ins, "p1_raw", "p1", *calibrate_asymmetric_int8(cal_acts["p1"], symmetric=True))
    ns.append(helper.make_node("Add", [s0, p1], ["r1_raw"]))
    r1 = append_qdq(ns, ins, "r1_raw", "r1", *calibrate_asymmetric_int8(cal_acts["r1"], symmetric=True))

    wex2_dq = add_conv_weight_dq_4d(ns, ins, "ex2", w_ex2)
    wdw2_dq = add_conv_weight_dq_4d(ns, ins, "dw2", w_dw2)
    wpj2_dq = add_conv_weight_dq_4d(ns, ins, "pj2", w_pj2)
    ns.extend([
        helper.make_node("Conv", [r1, wex2_dq], ["e2_raw"], kernel_shape=[1, 1]),
        helper.make_node("Clip", ["e2_raw", "c0", "c6"], ["e2_c"]),
    ])
    e2 = append_qdq(ns, ins, "e2_c", "e2", *calibrate_asymmetric_int8(cal_acts["e2"]))
    ns.extend([
        helper.make_node("Conv", [e2, wdw2_dq], ["d2_raw"], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1], group=48),
        helper.make_node("Clip", ["d2_raw", "c0", "c6"], ["d2_c"]),
    ])
    d2 = append_qdq(ns, ins, "d2_c", "d2", *calibrate_asymmetric_int8(cal_acts["d2"]))
    ns.extend([
        helper.make_node("Conv", [d2, wpj2_dq], ["p2_raw"], kernel_shape=[1, 1]),
        helper.make_node("Clip", ["p2_raw", "c0", "c6"], ["p2_c"]),
    ])
    p2 = append_qdq(ns, ins, "p2_c", "p2", *calibrate_asymmetric_int8(cal_acts["p2"]))

    ns.append(helper.make_node("GlobalAveragePool", [p2], ["gap_raw"]))
    gap_q = append_qdq(ns, ins, "gap_raw", "gap_q", *calibrate_asymmetric_int8(cal_acts["gap"]))
    ns.append(helper.make_node("Flatten", [gap_q], ["flat"], axis=1))
    wfc_dq = add_weight_dq_2d(ns, ins, "fc", w_fc)
    ins.append(numpy_helper.from_array(b_fc, "fc_b"))
    ns.extend([
        helper.make_node("MatMul", ["flat", wfc_dq], ["fc_mm"]),
        helper.make_node("Add", ["fc_mm", "fc_b"], ["fc_raw"]),
    ])
    yout = append_qdq(ns, ins, "fc_raw", "yout", *calibrate_asymmetric_int8(cal_lg, symmetric=True))
    ns.append(helper.make_node("Identity", [yout], ["Y"]))

    proto = helper.make_model(
        helper.make_graph(
            ns, "l2_mobilenetv2_int8",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 3, 16, 16])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 8])],
            ins,
        ),
        opset_imports=[helper.make_opsetid("", 21)],
        ir_version=10,
    )
    return proto, ds["x_test"], ds["y_test"], fp_te


def _build_l2_sppf_unet_seg(cache_dir: Path) -> tuple[onnx.ModelProto, np.ndarray, np.ndarray, np.ndarray]:
    ds  = load_or_build_vision16_dataset(cache_dir=cache_dir)
    rng = np.random.default_rng(2301)

    w_e1  = make_gabor_rgb_filters(16, kh=3, seed=2302)
    b_e1  = np.full((16,), 0.10, dtype=np.float32)
    w_c2  = rng.normal(0.0, math.sqrt(2.0 / (16 * 9)) * 0.65, size=(16, 16, 3, 3)).astype(np.float32)
    w_sp  = rng.normal(0.0, math.sqrt(2.0 / 48) * 0.65, size=(16, 48, 1, 1)).astype(np.float32)
    w_fu  = rng.normal(0.0, math.sqrt(2.0 / (32 * 9)) * 0.65, size=(32, 32, 3, 3)).astype(np.float32)
    b_fu  = np.full((32,), 0.08, dtype=np.float32)

    def _neck(x: np.ndarray) -> dict[str, np.ndarray]:
        e1  = np.maximum(conv2d_nchw_fp32(x, w_e1, b_e1, stride=1, pad=1), 0.0)   # [N, 16, 16, 16]
        mp0 = maxpool2d_nchw_fp32(e1, kh=2, stride=2)                              # [N, 16, 8, 8]
        p4  = np.maximum(conv2d_nchw_fp32(mp0, w_c2, None, stride=1, pad=1), 0.0)  # [N, 16, 8, 8]
        m1  = maxpool2d_nchw_fp32(p4, kh=3, stride=1, pad=1)
        m2  = maxpool2d_nchw_fp32(m1, kh=3, stride=1, pad=1)
        spc = np.concatenate([p4, m1, m2], axis=1)                                 # [N, 48, 8, 8]
        spo = np.maximum(conv2d_nchw_fp32(spc, w_sp), 0.0)                         # [N, 16, 8, 8]
        up  = np.repeat(np.repeat(spo, 2, axis=2), 2, axis=3)                      # [N, 16, 16, 16]
        cat = np.concatenate([e1, up], axis=1)                                     # [N, 32, 16, 16]
        fu  = np.maximum(conv2d_nchw_fp32(cat, w_fu, b_fu, stride=1, pad=1), 0.0)  # [N, 32, 16, 16]
        return {"e1": e1, "p4": p4, "m1": m1, "m2": m2, "spc": spc, "spo": spo, "up": up, "cat": cat, "fu": fu}

    tr_acts = _neck(ds["x_train"][:320])
    # Fit pixelwise `1x1` segmentation head `[32 -> 2]` on `320 * 256 = 81,920` pixels!
    pix_feats  = tr_acts["fu"].transpose(0, 2, 3, 1).reshape(-1, 32)
    pix_labels = ds["seg_train"][:320].reshape(-1).astype(np.int64)
    w_hd_2d, b_hd = fit_ridge_classifier(pix_feats, pix_labels, num_classes=2, reg=2.0, epochs_adam=60, lr=0.03)
    w_hd = np.ascontiguousarray(w_hd_2d.T[:, :, None, None], dtype=np.float32)  # [2, 32, 1, 1]

    cal_acts = _neck(ds["x_train"][:96])
    cal_out  = conv2d_nchw_fp32(cal_acts["fu"], w_hd, b_hd)
    te_acts  = _neck(ds["x_test"])
    fp_te    = conv2d_nchw_fp32(te_acts["fu"], w_hd, b_hd)

    # Note: Concat requires shared quantization scale/zp across concatenated branches for zero-LUT DMA copy!
    sc_sp, zp_sp   = calibrate_asymmetric_int8(cal_acts["spc"])
    sc_cat, zp_cat = calibrate_asymmetric_int8(cal_acts["cat"])

    ns, ins = [], [
        numpy_helper.from_array(np.array([], dtype=np.float32), "roi"),
        numpy_helper.from_array(np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32), "sc2x"),
    ]
    x0 = append_qdq(ns, ins, "X", "in0", *calibrate_asymmetric_int8(ds["x_train"][:96], symmetric=True))

    we1_dq = add_conv_weight_dq_4d(ns, ins, "e1", w_e1)
    ins.append(numpy_helper.from_array(b_e1, "e1_b"))
    ns.extend([
        helper.make_node("Conv", [x0, we1_dq, "e1_b"], ["e1_raw"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["e1_raw"], ["e1_r"]),
    ])
    e1_q = append_qdq(ns, ins, "e1_r", "e1_q", sc_cat, zp_cat)
    ns.append(helper.make_node("MaxPool", [e1_q], ["mp0_raw"], kernel_shape=[2, 2], strides=[2, 2]))
    mp0_q = append_qdq(ns, ins, "mp0_raw", "mp0_q", sc_cat, zp_cat)

    wc2_dq = add_conv_weight_dq_4d(ns, ins, "c2", w_c2)
    ns.extend([
        helper.make_node("Conv", [mp0_q, wc2_dq], ["p4_raw"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["p4_raw"], ["p4_r"]),
    ])
    p4_q = append_qdq(ns, ins, "p4_r", "p4_q", sc_sp, zp_sp)
    ns.append(helper.make_node("MaxPool", [p4_q], ["m1_raw"], kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1]))
    m1_q = append_qdq(ns, ins, "m1_raw", "m1_q", sc_sp, zp_sp)
    ns.append(helper.make_node("MaxPool", [m1_q], ["m2_raw"], kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1]))
    m2_q = append_qdq(ns, ins, "m2_raw", "m2_q", sc_sp, zp_sp)
    ns.append(helper.make_node("Concat", [p4_q, m1_q, m2_q], ["spc_raw"], axis=1))
    spc_q = append_qdq(ns, ins, "spc_raw", "spc_q", sc_sp, zp_sp)

    wsp_dq = add_conv_weight_dq_4d(ns, ins, "sp", w_sp)
    ns.extend([
        helper.make_node("Conv", [spc_q, wsp_dq], ["spo_raw"], kernel_shape=[1, 1]),
        helper.make_node("Relu", ["spo_raw"], ["spo_r"]),
    ])
    spo_q = append_qdq(ns, ins, "spo_r", "spo_q", sc_cat, zp_cat)
    ns.append(helper.make_node("Resize", [spo_q, "roi", "sc2x"], ["up_raw"], mode="nearest"))
    up_q = append_qdq(ns, ins, "up_raw", "up_q", sc_cat, zp_cat)
    ns.append(helper.make_node("Concat", [e1_q, up_q], ["cat_raw"], axis=1))
    cat_q = append_qdq(ns, ins, "cat_raw", "cat_q", sc_cat, zp_cat)

    wfu_dq = add_conv_weight_dq_4d(ns, ins, "fu", w_fu)
    ins.append(numpy_helper.from_array(b_fu, "fu_b"))
    ns.extend([
        helper.make_node("Conv", [cat_q, wfu_dq, "fu_b"], ["fu_raw"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["fu_raw"], ["fu_r"]),
    ])
    fu_q = append_qdq(ns, ins, "fu_r", "fu_q", *calibrate_asymmetric_int8(cal_acts["fu"]))

    whd_dq = add_conv_weight_dq_4d(ns, ins, "hd", w_hd)
    ins.append(numpy_helper.from_array(b_hd, "hd_b"))
    ns.append(helper.make_node("Conv", [fu_q, whd_dq, "hd_b"], ["hd_raw"], kernel_shape=[1, 1]))
    yout = append_qdq(ns, ins, "hd_raw", "yout", *calibrate_asymmetric_int8(cal_out, symmetric=True))
    ns.append(helper.make_node("Identity", [yout], ["Y"]))

    proto = helper.make_model(
        helper.make_graph(
            ns, "l2_sppf_unet_seg_int8",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 3, 16, 16])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 2, 16, 16])],
            ins,
        ),
        opset_imports=[helper.make_opsetid("", 21)],
        ir_version=10,
    )
    return proto, ds["x_test"], ds["seg_test"], fp_te


# Level 3 Builders (TinyLLM INT8 & W4A8 Group-Quant + MatMulNBits, ViT-Tiny INT8) ------------------

def _get_or_train_tinyllm_weights(cache_dir: Path, seq_ds: dict[str, Any]) -> dict[str, np.ndarray]:
    wt_path = cache_dir / f"weights_l3_tinyllm_{CACHE_SCHEMA_VERSION}.npz"
    if wt_path.is_file():
        d = np.load(wt_path)
        return {k: d[k] for k in d.files}

    rng = np.random.default_rng(3101)
    d_model = 32
    ffn_dim = 64
    rms1_g = rng.uniform(0.92, 1.08, size=(d_model,)).astype(np.float32)
    rms2_g = rng.uniform(0.92, 1.08, size=(d_model,)).astype(np.float32)

    # Structured identity-plus-orthogonal Q/K/V/O & SwiGLU weights so attention retrieves context motifs:
    eye = np.eye(d_model, dtype=np.float32)
    wq = (0.75 * eye + rng.normal(0.0, 0.12, (d_model, d_model))).astype(np.float32)
    wk = (0.75 * eye + rng.normal(0.0, 0.12, (d_model, d_model))).astype(np.float32)
    wv = (0.65 * eye + rng.normal(0.0, 0.15, (d_model, d_model))).astype(np.float32)
    wo = (0.60 * eye + rng.normal(0.0, 0.12, (d_model, d_model))).astype(np.float32)
    w_gate = rng.normal(0.0, math.sqrt(2.0 / d_model) * 0.55, (d_model, ffn_dim)).astype(np.float32)
    w_up   = rng.normal(0.0, math.sqrt(2.0 / d_model) * 0.55, (d_model, ffn_dim)).astype(np.float32)
    w_dn   = rng.normal(0.0, math.sqrt(2.0 / ffn_dim) * 0.45, (ffn_dim, d_model)).astype(np.float32)

    params = {
        "rms1_g": rms1_g, "rms2_g": rms2_g,
        "wq": wq, "wk": wk, "wv": wv, "wo": wo,
        "w_gate": w_gate, "w_up": w_up, "w_dn": w_dn,
    }
    tr_acts = _eval_tinyllm_backbone(seq_ds["x_train"], params)
    w_lm, b_lm = fit_ridge_classifier(tr_acts["last_tok"], seq_ds["y_train"], num_classes=8, reg=0.5, epochs_adam=120, lr=0.03)
    params["w_lm"] = w_lm
    params["b_lm"] = b_lm
    np.savez_compressed(wt_path, **params)
    return params


def _eval_tinyllm_backbone(x: np.ndarray, p: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    bsz, seq_len, d_model = x.shape
    n_heads  = 2
    head_dim = d_model // n_heads
    inv_sqrt = 1.0 / math.sqrt(head_dim)

    n1 = rmsnorm_fp32(x, p["rms1_g"])
    q  = n1 @ p["wq"]
    k  = n1 @ p["wk"]
    v  = n1 @ p["wv"]

    qh = q.reshape(bsz, seq_len, n_heads, head_dim).transpose(0, 2, 1, 3)
    kh = k.reshape(bsz, seq_len, n_heads, head_dim).transpose(0, 2, 3, 1)
    vh = v.reshape(bsz, seq_len, n_heads, head_dim).transpose(0, 2, 1, 3)
    qk = (qh @ kh) * inv_sqrt
    sm = softmax_fp32(qk, axis=-1)
    ct = (sm @ vh).transpose(0, 2, 1, 3).reshape(bsz, seq_len, d_model)
    at = ct @ p["wo"]
    r1 = x + at

    n2   = rmsnorm_fp32(r1, p["rms2_g"])
    gate = n2 @ p["w_gate"]
    silu = gate * sigmoid_fp32(gate)
    up   = n2 @ p["w_up"]
    sw   = silu * up
    dn   = sw @ p["w_dn"]
    r2   = r1 + dn
    last = r2[:, -1, :]
    return {
        "n1": n1, "q": q, "k": k, "v": v, "qk": qk, "ct": ct, "at": at, "r1": r1,
        "n2": n2, "gate": gate, "silu": silu, "up": up, "sw": sw, "dn": dn, "r2": r2, "last_tok": last,
    }


def _build_l3_tinyllm(cache_dir: Path, w4: bool) -> tuple[onnx.ModelProto, np.ndarray, np.ndarray, np.ndarray]:
    ds  = load_or_build_sequence_dataset(cache_dir=cache_dir)
    wts = _get_or_train_tinyllm_weights(cache_dir, ds)

    seq_len, d_model, n_heads, ffn_dim = 16, 32, 2, 64
    head_dim = d_model // n_heads
    wb = 4 if w4 else 8

    x_cal = ds["x_train"][:128]
    acts  = _eval_tinyllm_backbone(x_cal, wts)
    cal_lg = acts["last_tok"] @ wts["w_lm"] + wts["b_lm"]
    te_acts = _eval_tinyllm_backbone(ds["x_test"], wts)
    fp_te   = (te_acts["last_tok"] @ wts["w_lm"] + wts["b_lm"]).astype(np.float32)

    ns, ins = [], [
        numpy_helper.from_array(wts["rms1_g"], "rms1_g"),
        numpy_helper.from_array(wts["rms2_g"], "rms2_g"),
        numpy_helper.from_array(np.array([1, seq_len, n_heads, head_dim], dtype=np.int64), "sh4"),
        numpy_helper.from_array(np.array([1, seq_len, d_model], dtype=np.int64), "sh3"),
        numpy_helper.from_array(np.array(1.0 / math.sqrt(head_dim), dtype=np.float32), "qk_sc_c"),
        numpy_helper.from_array(np.array([seq_len - 1], dtype=np.int64), "sl_st"),
        numpy_helper.from_array(np.array([seq_len], dtype=np.int64), "sl_en"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "sl_ax"),
        numpy_helper.from_array(np.array([1, d_model], dtype=np.int64), "sh_last"),
    ]

    cur = append_qdq(ns, ins, "X", "in0", *calibrate_asymmetric_int8(x_cal, symmetric=True))
    ns.append(helper.make_node("SimplifiedLayerNormalization", [cur, "rms1_g"], ["rms1_r"], axis=-1, epsilon=1e-5))
    n1 = append_qdq(ns, ins, "rms1_r", "n1", *calibrate_asymmetric_int8(acts["n1"], symmetric=True))

    q = append_trained_proj_or_matmul_nbits(ns, ins, "mhsa_q", n1, wts["wq"], None, w_bits=wb, block_size=16, out_sc=calibrate_asymmetric_int8(acts["q"], symmetric=True)[0])
    k = append_trained_proj_or_matmul_nbits(ns, ins, "mhsa_k", n1, wts["wk"], None, w_bits=wb, block_size=16, out_sc=calibrate_asymmetric_int8(acts["k"], symmetric=True)[0])
    v = append_trained_proj_or_matmul_nbits(ns, ins, "mhsa_v", n1, wts["wv"], None, w_bits=wb, block_size=16, out_sc=calibrate_asymmetric_int8(acts["v"], symmetric=True)[0])

    for tag, src in (("q", q), ("k", k), ("v", v)):
        ns.append(helper.make_node("Reshape", [src, "sh4"], [f"{tag}4"]))
    ns.append(helper.make_node("Transpose", ["q4"], ["qh"], perm=[0, 2, 1, 3]))
    ns.append(helper.make_node("Transpose", ["v4"], ["vh"], perm=[0, 2, 1, 3]))
    ns.append(helper.make_node("Transpose", ["k4"], ["kh"], perm=[0, 2, 1, 3]))
    ns.append(helper.make_node("Transpose", ["kh"], ["kt"], perm=[0, 1, 3, 2]))

    ns.append(helper.make_node("MatMul", ["qh", "kt"], ["qk_raw"]))
    ns.append(helper.make_node("Mul", ["qk_raw", "qk_sc_c"], ["qk_sc"]))
    qk_q = append_qdq(ns, ins, "qk_sc", "qk_q", *calibrate_asymmetric_int8(acts["qk"], symmetric=True))
    ns.append(helper.make_node("Softmax", [qk_q], ["sm_raw"], axis=-1))
    sm_q = append_qdq(ns, ins, "sm_raw", "sm_q", 1.0 / 128.0, -128)
    ns.append(helper.make_node("MatMul", [sm_q, "vh"], ["ctx_raw"]))
    ctx_q = append_qdq(ns, ins, "ctx_raw", "ctx_q", *calibrate_asymmetric_int8(acts["ct"], symmetric=True))
    ns.append(helper.make_node("Transpose", [ctx_q], ["ctx_tr"], perm=[0, 2, 1, 3]))
    ns.append(helper.make_node("Reshape", ["ctx_tr", "sh3"], ["ctx3"]))
    at = append_trained_proj_or_matmul_nbits(ns, ins, "mhsa_o", "ctx3", wts["wo"], None, w_bits=wb, block_size=16, out_sc=calibrate_asymmetric_int8(acts["at"], symmetric=True)[0])

    ns.append(helper.make_node("Add", [cur, at], ["r1_raw"]))
    r1 = append_qdq(ns, ins, "r1_raw", "r1", *calibrate_asymmetric_int8(acts["r1"], symmetric=True))

    ns.append(helper.make_node("SimplifiedLayerNormalization", [r1, "rms2_g"], ["rms2_r"], axis=-1, epsilon=1e-5))
    n2 = append_qdq(ns, ins, "rms2_r", "n2", *calibrate_asymmetric_int8(acts["n2"], symmetric=True))

    sc_gate, _ = calibrate_asymmetric_int8(acts["gate"], symmetric=True)
    sc_up, _   = calibrate_asymmetric_int8(acts["up"],   symmetric=True)
    sc_dn, _   = calibrate_asymmetric_int8(acts["dn"],   symmetric=True)
    gate = append_trained_proj_or_matmul_nbits(ns, ins, "ffn_gate", n2, wts["w_gate"], None, w_bits=wb, block_size=16, out_sc=sc_gate)
    ns.append(helper.make_node("Sigmoid", [gate], ["gsig_r"]))
    gsig = append_qdq(ns, ins, "gsig_r", "gsig", 1.0 / 128.0, -128)
    ns.append(helper.make_node("Mul", [gate, gsig], ["silu_r"]))
    silu = append_qdq(ns, ins, "silu_r", "silu", *calibrate_asymmetric_int8(acts["silu"]))
    up   = append_trained_proj_or_matmul_nbits(ns, ins, "ffn_up", n2, wts["w_up"], None, w_bits=wb, block_size=16, out_sc=sc_up)
    ns.append(helper.make_node("Mul", [silu, up], ["sw_r"]))
    sw   = append_qdq(ns, ins, "sw_r", "sw", *calibrate_asymmetric_int8(acts["sw"], symmetric=True))
    dn   = append_trained_proj_or_matmul_nbits(ns, ins, "ffn_dn", sw, wts["w_dn"], None, w_bits=wb, block_size=16, out_sc=sc_dn)
    ns.append(helper.make_node("Add", [r1, dn], ["r2_raw"]))
    r2   = append_qdq(ns, ins, "r2_raw", "r2", *calibrate_asymmetric_int8(acts["r2"], symmetric=True))

    ns.extend([
        helper.make_node("Slice", [r2, "sl_st", "sl_en", "sl_ax"], ["last3"]),
        helper.make_node("Reshape", ["last3", "sh_last"], ["last2"]),
    ])
    sc_out, zp_out = calibrate_asymmetric_int8(cal_lg, symmetric=True)
    yout = append_trained_proj_or_matmul_nbits(ns, ins, "lm_head", "last2", wts["w_lm"], wts["b_lm"], w_bits=wb, block_size=16, out_sc=sc_out, out_zp=zp_out)
    ns.append(helper.make_node("Identity", [yout], ["Y"]))

    opsets = [helper.make_opsetid("", 21)] + ([helper.make_opsetid("com.microsoft", 1)] if w4 else [])
    proto = helper.make_model(
        helper.make_graph(
            ns,
            f"l3_tinyllm_{'w4a8_grp' if w4 else 'int8'}",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, seq_len, d_model])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 8])],
            ins,
        ),
        opset_imports=opsets,
        ir_version=10,
    )
    return proto, ds["x_test"], ds["y_test"], fp_te


def _build_l3_vit_patch(cache_dir: Path) -> tuple[onnx.ModelProto, np.ndarray, np.ndarray, np.ndarray]:
    ds  = load_or_build_vision16_dataset(cache_dir=cache_dir)
    rng = np.random.default_rng(3201)

    d_model, n_heads, ffn_dim, seq_len = 32, 2, 64, 16
    head_dim = d_model // n_heads
    inv_sqrt = 1.0 / math.sqrt(head_dim)

    w_pt  = make_gabor_rgb_filters(d_model, kh=4, seed=3202)
    b_pt  = np.zeros((d_model,), dtype=np.float32)
    # Use `[CLS] + 16 patches = 17` tokens (`ViT-Tiny` non-16-aligned `S=17`), where `[CLS]`
    # attends uniformly + contextually over all 16 spatial patches!
    seq_tot = seq_len + 1
    cls_sc  = 0.02
    cls_q   = np.clip(np.rint(rng.normal(0.0, 0.12, (1, 1, d_model)) / cls_sc), -127, 127).astype(np.int8)
    cls_deq = cls_q.astype(np.float32) * cls_sc
    pos_f   = (rng.normal(0.0, 0.04, size=(1, seq_tot, d_model))).astype(np.float32)
    pos_sc  = 0.015
    pos_q   = np.clip(np.rint(pos_f / pos_sc), -127, 127).astype(np.int8)
    pos_deq = pos_q.astype(np.float32) * pos_sc

    eye   = np.eye(d_model, dtype=np.float32)
    ln1_g = rng.uniform(0.92, 1.08, size=(d_model,)).astype(np.float32)
    ln1_b = rng.uniform(-0.02, 0.02, size=(d_model,)).astype(np.float32)
    ln2_g = rng.uniform(0.92, 1.08, size=(d_model,)).astype(np.float32)
    ln2_b = rng.uniform(-0.02, 0.02, size=(d_model,)).astype(np.float32)
    lnf_g = rng.uniform(0.92, 1.08, size=(d_model,)).astype(np.float32)
    lnf_b = rng.uniform(-0.02, 0.02, size=(d_model,)).astype(np.float32)
    wq = (0.45 * eye + rng.normal(0.0, 0.08, (d_model, d_model))).astype(np.float32)
    wk = (0.45 * eye + rng.normal(0.0, 0.08, (d_model, d_model))).astype(np.float32)
    wv = (0.80 * eye + rng.normal(0.0, 0.12, (d_model, d_model))).astype(np.float32)
    wo = (0.75 * eye + rng.normal(0.0, 0.12, (d_model, d_model))).astype(np.float32)
    w_fc1 = rng.normal(0.0, math.sqrt(2.0 / d_model) * 0.55, (d_model, ffn_dim)).astype(np.float32)
    w_fc2 = rng.normal(0.0, math.sqrt(2.0 / ffn_dim) * 0.45, (ffn_dim, d_model)).astype(np.float32)

    def _backbone(x: np.ndarray) -> dict[str, np.ndarray]:
        bsz = x.shape[0]
        pt  = conv2d_nchw_fp32(x, w_pt, b_pt, stride=4, pad=0)              # [N, 32, 4, 4]
        tk0 = pt.transpose(0, 2, 3, 1).reshape(bsz, seq_len, d_model)       # [N, 16, 32] (exact NHWC patch order!)
        cls_rep = np.broadcast_to(cls_deq, (bsz, 1, d_model))
        tkc = np.concatenate([cls_rep, tk0], axis=1)                        # [N, 17, 32]
        tki = tkc + pos_deq

        n1 = layernorm_fp32(tki, ln1_g, ln1_b)
        q, k, v = n1 @ wq, n1 @ wk, n1 @ wv
        qh = q.reshape(bsz, seq_tot, n_heads, head_dim).transpose(0, 2, 1, 3)
        kh = k.reshape(bsz, seq_tot, n_heads, head_dim).transpose(0, 2, 3, 1)
        vh = v.reshape(bsz, seq_tot, n_heads, head_dim).transpose(0, 2, 1, 3)
        qk = (qh @ kh) * inv_sqrt
        sm = softmax_fp32(qk, axis=-1)
        ct = (sm @ vh).transpose(0, 2, 1, 3).reshape(bsz, seq_tot, d_model)
        at = ct @ wo
        r1 = tki + at

        n2  = layernorm_fp32(r1, ln2_g, ln2_b)
        fc1 = n2 @ w_fc1
        gel = gelu_fp32(fc1)
        fc2 = gel @ w_fc2
        r2  = r1 + fc2

        lnf  = layernorm_fp32(r2, lnf_g, lnf_b)
        pool = lnf[:, 0, :]
        return {
            "pt": pt, "tk0": tk0, "tkc": tkc, "tki": tki, "n1": n1, "q": q, "k": k, "v": v,
            "qk": qk, "ct": ct, "at": at, "r1": r1, "n2": n2, "fc1": fc1, "gel": gel,
            "fc2": fc2, "r2": r2, "lnf": lnf, "pool": pool,
        }

    tr_acts = _backbone(ds["x_train"])
    w_hd, b_hd = fit_ridge_classifier(tr_acts["pool"], ds["y_train"], num_classes=8, reg=0.6, epochs_adam=140, lr=0.03)
    cal_acts = _backbone(ds["x_train"][:128])
    cal_lg   = cal_acts["pool"] @ w_hd + b_hd
    fp_te    = (_backbone(ds["x_test"])["pool"] @ w_hd + b_hd).astype(np.float32)

    sc_tok, zp_tok = calibrate_asymmetric_int8(cal_acts["tkc"], symmetric=True)
    # Match `cls_q` scale to `sc_tok` so `Concat([cls_dq, tok16])` is zero-LUT DMA copy!
    cls_q_matched = np.clip(np.rint(cls_deq / sc_tok), -127, 127).astype(np.int8)

    ns, ins = [], [
        numpy_helper.from_array(b_pt, "patch_b"),
        numpy_helper.from_array(np.array([1, seq_len, d_model], dtype=np.int64), "sh_seq16"),
        numpy_helper.from_array(cls_q_matched, "cls_q"),
        numpy_helper.from_array(np.array(sc_tok, dtype=np.float32), "cls_sc"),
        numpy_helper.from_array(np.array(zp_tok, dtype=np.int8), "cls_zp"),
        numpy_helper.from_array(pos_q, "pos_q"),
        numpy_helper.from_array(np.array(pos_sc, dtype=np.float32), "pos_sc"),
        numpy_helper.from_array(np.array(0, dtype=np.int8), "pos_zp"),
        numpy_helper.from_array(ln1_g, "ln1_g"), numpy_helper.from_array(ln1_b, "ln1_b"),
        numpy_helper.from_array(ln2_g, "ln2_g"), numpy_helper.from_array(ln2_b, "ln2_b"),
        numpy_helper.from_array(lnf_g, "lnf_g"), numpy_helper.from_array(lnf_b, "lnf_b"),
        numpy_helper.from_array(np.array([1, seq_tot, n_heads, head_dim], dtype=np.int64), "sh4"),
        numpy_helper.from_array(np.array([1, seq_tot, d_model], dtype=np.int64), "sh3"),
        numpy_helper.from_array(np.array(inv_sqrt, dtype=np.float32), "qk_sc_c"),
        numpy_helper.from_array(np.array([0], dtype=np.int64), "sl0"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "sl1"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "sl_ax"),
        numpy_helper.from_array(np.array([1, d_model], dtype=np.int64), "sh_cls2"),
    ]

    x0 = append_qdq(ns, ins, "X", "in0", *calibrate_asymmetric_int8(ds["x_train"][:128], symmetric=True))
    wpt_dq = add_conv_weight_dq_4d(ns, ins, "patch", w_pt)
    ns.append(helper.make_node("Conv", [x0, wpt_dq, "patch_b"], ["pt_raw"], kernel_shape=[4, 4], strides=[4, 4]))
    pt_q = append_qdq(ns, ins, "pt_raw", "pt_q", sc_tok, zp_tok)
    ns.extend([
        helper.make_node("Transpose", [pt_q], ["pt_nhwc"], perm=[0, 2, 3, 1]),
        helper.make_node("Reshape", ["pt_nhwc", "sh_seq16"], ["tok16"]),
        helper.make_node("DequantizeLinear", ["cls_q", "cls_sc", "cls_zp"], ["cls_dq"]),
        helper.make_node("Concat", ["cls_dq", "tok16"], ["tok17_r"], axis=1),
    ])
    tok17 = append_qdq(ns, ins, "tok17_r", "tok17", sc_tok, zp_tok)
    ns.extend([
        helper.make_node("DequantizeLinear", ["pos_q", "pos_sc", "pos_zp"], ["pos_dq"]),
        helper.make_node("Add", [tok17, "pos_dq"], ["tki_r"]),
    ])
    tki = append_qdq(ns, ins, "tki_r", "tki", *calibrate_asymmetric_int8(cal_acts["tki"], symmetric=True))

    ns.append(helper.make_node("LayerNormalization", [tki, "ln1_g", "ln1_b"], ["ln1_r"], axis=-1, epsilon=1e-5))
    n1 = append_qdq(ns, ins, "ln1_r", "n1", *calibrate_asymmetric_int8(cal_acts["n1"], symmetric=True))

    q = append_trained_proj_or_matmul_nbits(ns, ins, "v_q", n1, wq, None, w_bits=8, out_sc=calibrate_asymmetric_int8(cal_acts["q"], symmetric=True)[0])
    k = append_trained_proj_or_matmul_nbits(ns, ins, "v_k", n1, wk, None, w_bits=8, out_sc=calibrate_asymmetric_int8(cal_acts["k"], symmetric=True)[0])
    v = append_trained_proj_or_matmul_nbits(ns, ins, "v_v", n1, wv, None, w_bits=8, out_sc=calibrate_asymmetric_int8(cal_acts["v"], symmetric=True)[0])

    for tag, src in (("q", q), ("k", k), ("v", v)):
        ns.append(helper.make_node("Reshape", [src, "sh4"], [f"{tag}4"]))
    ns.append(helper.make_node("Transpose", ["q4"], ["qh"], perm=[0, 2, 1, 3]))
    ns.append(helper.make_node("Transpose", ["v4"], ["vh"], perm=[0, 2, 1, 3]))
    ns.append(helper.make_node("Transpose", ["k4"], ["kh"], perm=[0, 2, 1, 3]))
    ns.append(helper.make_node("Transpose", ["kh"], ["kt"], perm=[0, 1, 3, 2]))

    ns.append(helper.make_node("MatMul", ["qh", "kt"], ["qk_raw"]))
    ns.append(helper.make_node("Mul", ["qk_raw", "qk_sc_c"], ["qk_sc"]))
    qk_q = append_qdq(ns, ins, "qk_sc", "qk_q", *calibrate_asymmetric_int8(acts_qk := cal_acts["qk"], symmetric=True))
    del acts_qk
    ns.append(helper.make_node("Softmax", [qk_q], ["sm_raw"], axis=-1))
    sm_q = append_qdq(ns, ins, "sm_raw", "sm_q", 1.0 / 128.0, -128)
    ns.append(helper.make_node("MatMul", [sm_q, "vh"], ["ctx_raw"]))
    ctx_q = append_qdq(ns, ins, "ctx_raw", "ctx_q", *calibrate_asymmetric_int8(cal_acts["ct"], symmetric=True))
    ns.append(helper.make_node("Transpose", [ctx_q], ["ctx_tr"], perm=[0, 2, 1, 3]))
    ns.append(helper.make_node("Reshape", ["ctx_tr", "sh3"], ["ctx3"]))
    at = append_trained_proj_or_matmul_nbits(ns, ins, "v_o", "ctx3", wo, None, w_bits=8, out_sc=calibrate_asymmetric_int8(cal_acts["at"], symmetric=True)[0])

    ns.append(helper.make_node("Add", [tki, at], ["r1_raw"]))
    r1 = append_qdq(ns, ins, "r1_raw", "r1", *calibrate_asymmetric_int8(cal_acts["r1"], symmetric=True))

    ns.append(helper.make_node("LayerNormalization", [r1, "ln2_g", "ln2_b"], ["ln2_r"], axis=-1, epsilon=1e-5))
    n2  = append_qdq(ns, ins, "ln2_r", "n2", *calibrate_asymmetric_int8(cal_acts["n2"], symmetric=True))
    fc1 = append_trained_proj_or_matmul_nbits(ns, ins, "v_fc1", n2, w_fc1, None, w_bits=8, out_sc=calibrate_asymmetric_int8(cal_acts["fc1"], symmetric=True)[0])
    ns.append(helper.make_node("Gelu", [fc1], ["gelu_r"]))
    gel = append_qdq(ns, ins, "gelu_r", "gel", *calibrate_asymmetric_int8(cal_acts["gel"]))
    fc2 = append_trained_proj_or_matmul_nbits(ns, ins, "v_fc2", gel, w_fc2, None, w_bits=8, out_sc=calibrate_asymmetric_int8(cal_acts["fc2"], symmetric=True)[0])
    ns.append(helper.make_node("Add", [r1, fc2], ["r2_raw"]))
    r2  = append_qdq(ns, ins, "r2_raw", "r2", *calibrate_asymmetric_int8(cal_acts["r2"], symmetric=True))

    ns.append(helper.make_node("LayerNormalization", [r2, "lnf_g", "lnf_b"], ["lnf_r"], axis=-1, epsilon=1e-5))
    lnf = append_qdq(ns, ins, "lnf_r", "lnf", *calibrate_asymmetric_int8(cal_acts["lnf"], symmetric=True))

    ns.extend([
        helper.make_node("Slice", [lnf, "sl0", "sl1", "sl_ax"], ["cls3"]),
        helper.make_node("Reshape", ["cls3", "sh_cls2"], ["pool2"]),
    ])

    sc_out, zp_out = calibrate_asymmetric_int8(cal_lg, symmetric=True)
    yout = append_trained_proj_or_matmul_nbits(ns, ins, "vhd", "pool2", w_hd, b_hd, w_bits=8, out_sc=sc_out, out_zp=zp_out)
    ns.append(helper.make_node("Identity", [yout], ["Y"]))

    proto = helper.make_model(
        helper.make_graph(
            ns, "l3_vit_patch_int8",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 3, 16, 16])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 8])],
            ins,
        ),
        opset_imports=[helper.make_opsetid("", 21)],
        ir_version=10,
    )
    return proto, ds["x_test"], ds["y_test"], fp_te


# Unified Cached Loader / Builder ------------------------------------------------------------------

def build_or_load_real_model(
    model_id: str,
    *,
    cache_dir: Path | str | None = None,
    mnist_dir: Path | str | None = None,
    force_rebuild: bool = False,
) -> RealModelArtifact:
    """Build (or load from `/tmp/opencode/litexnn/bench_cache/`) a real Level 1–3 benchmark model."""
    spec = next((m for m in MODEL_ZOO_CATALOG if m["model_id"] == model_id), None)
    if spec is None:
        valid = ", ".join(m["model_id"] for m in MODEL_ZOO_CATALOG)
        raise KeyError(f"Unknown model_id={model_id!r}; available: {valid}")

    croot     = resolve_cache_dir(cache_dir)
    mdir      = croot / "zoo" / CACHE_SCHEMA_VERSION / model_id
    mdir.mkdir(parents=True, exist_ok=True)
    onnx_path = mdir / f"{model_id}.onnx"
    npz_path  = mdir / f"{model_id}_eval.npz"
    meta_path = mdir / f"{model_id}_meta.json"

    is_seq = (spec["task_type"] == "sequence_cls")

    if not force_rebuild and onnx_path.is_file() and npz_path.is_file() and meta_path.is_file():
        data = np.load(npz_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return RealModelArtifact(
            model_id          = model_id,
            level             = int(spec["level"]),
            family            = str(spec["family"]),
            task_type         = str(spec["task_type"]),
            precision         = str(spec["precision"]),
            min_features      = HWFeature.parse(spec["min_features"]),
            description       = str(spec["description"]),
            onnx_path         = onnx_path,
            inputs_fp32       = data["inputs_fp32"],
            labels            = data["labels"],
            fp32_ref_outputs  = data["fp32_ref_outputs"],
            is_sequence_input = is_seq,
            extra_meta        = meta,
        )

    mnist_p = Path(mnist_dir).resolve() if mnist_dir is not None else None
    if model_id == "l1_mnist_mlp_int8":
        proto, x_te, y_te, fp_te = _build_l1_mnist_mlp(croot, w4=False, mnist_dir=mnist_p)
    elif model_id == "l1_mnist_mlp_w4a8":
        proto, x_te, y_te, fp_te = _build_l1_mnist_mlp(croot, w4=True, mnist_dir=mnist_p)
    elif model_id == "l1_mnist_lenet_int8":
        proto, x_te, y_te, fp_te = _build_l1_mnist_lenet(croot, w4=False, mnist_dir=mnist_p)
    elif model_id == "l1_mnist_lenet_w4a8":
        proto, x_te, y_te, fp_te = _build_l1_mnist_lenet(croot, w4=True, mnist_dir=mnist_p)
    elif model_id == "l2_resnet8_cifar_int8":
        proto, x_te, y_te, fp_te = _build_l2_resnet8(croot)
    elif model_id == "l2_mobilenetv2_int8":
        proto, x_te, y_te, fp_te = _build_l2_mobilenetv2(croot)
    elif model_id == "l2_sppf_unet_seg_int8":
        proto, x_te, y_te, fp_te = _build_l2_sppf_unet_seg(croot)
    elif model_id == "l3_tinyllm_int8":
        proto, x_te, y_te, fp_te = _build_l3_tinyllm(croot, w4=False)
    elif model_id == "l3_tinyllm_w4a8_grp":
        proto, x_te, y_te, fp_te = _build_l3_tinyllm(croot, w4=True)
    elif model_id == "l3_vit_patch_int8":
        proto, x_te, y_te, fp_te = _build_l3_vit_patch(croot)
    else:
        raise KeyError(model_id)

    onnx.save(proto, str(onnx_path))
    np.savez_compressed(npz_path, inputs_fp32=x_te, labels=y_te, fp32_ref_outputs=fp_te)
    meta = {
        "schema":      CACHE_SCHEMA_VERSION,
        "num_test":    int(x_te.shape[0]),
        "input_shape": list(x_te.shape[1:]),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    return RealModelArtifact(
        model_id          = model_id,
        level             = int(spec["level"]),
        family            = str(spec["family"]),
        task_type         = str(spec["task_type"]),
        precision         = str(spec["precision"]),
        min_features      = HWFeature.parse(spec["min_features"]),
        description       = str(spec["description"]),
        onnx_path         = onnx_path,
        inputs_fp32       = x_te,
        labels            = y_te,
        fp32_ref_outputs  = fp_te,
        is_sequence_input = is_seq,
        extra_meta        = meta,
    )


def compile_real_model_for_hw(
    artifact: RealModelArtifact,
    hw_cfg: HardwareConfig,
) -> dict[str, Any]:
    """Compile a `RealModelArtifact` into a `CompiledPackage` + operator count summary."""
    compiled = compile_onnx_to_package(str(artifact.onnx_path), hw_config=hw_cfg)
    ops_info = compute_layer_ops(compiled.lowered.layer_descs, tile_m=hw_cfg.tile_m)
    return {
        "compiled": compiled,
        "ops_info": ops_info,
    }
