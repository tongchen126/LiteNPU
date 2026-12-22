#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Shared MNIST 28x28 ONNX trainer, INT8 QDQ quantizer, and golden vector exporter.

Supports two architectures exercising all Tier-1 LiteNPU operators:
  1. `mlp` : Flatten -> Gemm(784->64) -> Relu -> Gemm(64->10)
  2. `cnn` : Conv(1->8, 3x3, pad=1) -> BatchNorm -> Relu -> MaxPool(2x2, s=2)
             -> Conv(8->16, 3x3, pad=1) -> BatchNorm -> Relu -> MaxPool(2x2, s=2)
             -> Flatten -> Gemm(784->32) -> Relu -> Gemm(32->10)

Usage:
  python3 -m litenpu.bench.fixtures.mnist.train_export --arch cnn --output-dir build/mnist_cnn
  python3 bench/fixtures/mnist/train_export.py --arch cnn --output-dir build/mnist_cnn
"""

import os
import json
import argparse
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

if __package__ in (None, ""):
    _ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    if _ROOT_DIR not in sys.path:
        sys.path.insert(0, _ROOT_DIR)
    _PARENT_DIR = os.path.dirname(_ROOT_DIR)
    if _PARENT_DIR not in sys.path:
        sys.path.insert(0, _PARENT_DIR)

from litenpu.common import get_build_dir
from litenpu.bench.fixtures.mnist.dataset import generate_mnist28_dataset, load_idx_mnist

# Pure-NumPy Differentiable Layers for Fast Offline Demo Training ----------------------------------

def _im2col_nchw(x: np.ndarray, kh: int, kw: int, pad: int = 1, stride: int = 1) -> np.ndarray:
    """Vectorized NCHW im2col returning `[N * OH * OW, C * kh * kw]`."""
    n, c, h, w = x.shape
    oh = (h + 2 * pad - kh) // stride + 1
    ow = (w + 2 * pad - kw) // stride + 1
    x_pad = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode="constant")
    s_n, s_c, s_h, s_w = x_pad.strides
    patches = np.lib.stride_tricks.as_strided(
        x_pad,
        shape=(n, oh, ow, c, kh, kw),
        strides=(s_n, s_h * stride, s_w * stride, s_c, s_h, s_w),
    )
    return np.ascontiguousarray(patches).reshape(n * oh * ow, c * kh * kw)


def _col2im_nchw(cols: np.ndarray, x_shape: tuple[int, ...], kh: int, kw: int, pad: int = 1, stride: int = 1) -> np.ndarray:
    n, c, h, w = x_shape
    oh = (h + 2 * pad - kh) // stride + 1
    ow = (w + 2 * pad - kw) // stride + 1
    patches = cols.reshape(n, oh, ow, c, kh, kw)
    dx_pad = np.zeros((n, c, h + 2 * pad, w + 2 * pad), dtype=np.float32)
    for i in range(kh):
        for j in range(kw):
            dx_pad[:, :, i:i + oh * stride:stride, j:j + ow * stride:stride] += patches[:, :, :, :, i, j].transpose(0, 3, 1, 2)
    if pad > 0:
        return dx_pad[:, :, pad:-pad, pad:-pad]
    return dx_pad


def _maxpool2x2_forward(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n, c, h, w = x.shape
    xr = x.reshape(n, c, h // 2, 2, w // 2, 2)
    out = xr.max(axis=(3, 5))
    mask = (xr == out[:, :, :, None, :, None])
    mask = mask / np.maximum(mask.sum(axis=(3, 5), keepdims=True), 1.0)
    return out, mask


def _maxpool2x2_backward(dout: np.ndarray, mask: np.ndarray, x_shape: tuple[int, ...]) -> np.ndarray:
    return (mask * dout[:, :, :, None, :, None]).reshape(x_shape).astype(np.float32)


class _BatchNorm2d:
    def __init__(self, channels: int, momentum: float = 0.1, eps: float = 1e-5):
        self.gamma        = np.ones(channels, dtype=np.float32)
        self.beta         = np.zeros(channels, dtype=np.float32)
        self.running_mean = np.zeros(channels, dtype=np.float32)
        self.running_var  = np.ones(channels, dtype=np.float32)
        self.momentum     = momentum
        self.eps          = eps
        self._cache       = None

    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        if training:
            mean = x.mean(axis=(0, 2, 3))
            var  = x.var(axis=(0, 2, 3))
            self.running_mean = (1.0 - self.momentum) * self.running_mean + self.momentum * mean
            self.running_var  = (1.0 - self.momentum) * self.running_var  + self.momentum * var
            inv_std = 1.0 / np.sqrt(var + self.eps)
            x_hat = (x - mean[None, :, None, None]) * inv_std[None, :, None, None]
            self._cache = (x_hat, inv_std)
        else:
            inv_std = 1.0 / np.sqrt(self.running_var + self.eps)
            x_hat = (x - self.running_mean[None, :, None, None]) * inv_std[None, :, None, None]
        return (self.gamma[None, :, None, None] * x_hat + self.beta[None, :, None, None]).astype(np.float32)

    def backward(self, dout: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x_hat, inv_std = self._cache
        m = dout.shape[0] * dout.shape[2] * dout.shape[3]
        dgamma = (dout * x_hat).sum(axis=(0, 2, 3))
        dbeta  = dout.sum(axis=(0, 2, 3))
        dx_hat = dout * self.gamma[None, :, None, None]
        dx = (inv_std[None, :, None, None] / m) * (
            m * dx_hat
            - dx_hat.sum(axis=(0, 2, 3), keepdims=True)
            - x_hat * (dx_hat * x_hat).sum(axis=(0, 2, 3), keepdims=True)
        )
        return dx.astype(np.float32), dgamma.astype(np.float32), dbeta.astype(np.float32)


class _AdamUpdater:
    def __init__(self, lr: float = 3e-3, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.lr    = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps   = eps
        self.t     = 0
        self.m     = {}
        self.v     = {}

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray]) -> None:
        self.t += 1
        for name, p in params.items():
            g = grads[name]
            m = self.m.setdefault(name, np.zeros_like(p))
            v = self.v.setdefault(name, np.zeros_like(p))
            m[:] = self.beta1 * m + (1.0 - self.beta1) * g
            v[:] = self.beta2 * v + (1.0 - self.beta2) * (g * g)
            m_hat = m / (1.0 - self.beta1 ** self.t)
            v_hat = v / (1.0 - self.beta2 ** self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def _cross_entropy_grad(logits: np.ndarray, labels: np.ndarray) -> tuple[float, np.ndarray]:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_s   = np.exp(shifted)
    probs   = exp_s / exp_s.sum(axis=1, keepdims=True)
    n       = labels.shape[0]
    loss    = float(-np.log(np.maximum(probs[np.arange(n), labels], 1e-9)).mean())
    dlogits = probs.copy()
    dlogits[np.arange(n), labels] -= 1.0
    dlogits /= n
    return loss, dlogits.astype(np.float32)


# Training & ONNX Construction ---------------------------------------------------------------------

def _train_mlp(
    x_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int,
    batch_size: int,
    seed: int,
) -> onnx.ModelProto:
    rng = np.random.default_rng(seed)
    params = {
        "w1": rng.normal(0.0, np.sqrt(2.0 / 784), (64, 784)).astype(np.float32),
        "b1": np.zeros(64, dtype=np.float32),
        "w2": rng.normal(0.0, np.sqrt(2.0 / 64), (10, 64)).astype(np.float32),
        "b2": np.zeros(10, dtype=np.float32),
    }
    opt = _AdamUpdater(lr=4e-3)
    n_samples = x_train.shape[0]

    for _ in range(epochs):
        perm = rng.permutation(n_samples)
        for start in range(0, n_samples, batch_size):
            idx = perm[start:start + batch_size]
            xb  = x_train[idx].reshape(len(idx), 784)
            yb  = y_train[idx]

            z1 = xb @ params["w1"].T + params["b1"]
            a1 = np.maximum(z1, 0.0)
            logits = a1 @ params["w2"].T + params["b2"]

            _, dlogits = _cross_entropy_grad(logits, yb)
            dw2 = dlogits.T @ a1
            db2 = dlogits.sum(axis=0)
            da1 = dlogits @ params["w2"]
            dz1 = da1 * (z1 > 0.0)
            dw1 = dz1.T @ xb
            db1 = dz1.sum(axis=0)
            opt.step(params, {"w1": dw1, "b1": db1, "w2": dw2, "b2": db2})

    in_vi  = helper.make_tensor_value_info("input",  TensorProto.FLOAT, [1, 1, 28, 28])
    out_vi = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 10])
    inits  = [numpy_helper.from_array(arr, name) for name, arr in params.items()]
    nodes  = [
        helper.make_node("Flatten", ["input"], ["flat"], name="flatten_0", axis=1),
        helper.make_node("Gemm", ["flat", "w1", "b1"], ["fc1"], name="gemm_0", transB=1),
        helper.make_node("Relu", ["fc1"], ["relu1"], name="relu_0"),
        helper.make_node("Gemm", ["relu1", "w2", "b2"], ["logits"], name="gemm_1", transB=1),
    ]
    graph = helper.make_graph(nodes, "litenpu_mnist_mlp", [in_vi], [out_vi], inits)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)


def _train_cnn(
    x_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int,
    batch_size: int,
    seed: int,
) -> onnx.ModelProto:
    rng = np.random.default_rng(seed)
    bn1 = _BatchNorm2d(8)
    bn2 = _BatchNorm2d(16)
    params = {
        "conv1_w": rng.normal(0.0, np.sqrt(2.0 / 9), (8, 1, 3, 3)).astype(np.float32),
        "conv1_b": np.zeros(8, dtype=np.float32),
        "bn1_gamma": bn1.gamma,
        "bn1_beta":  bn1.beta,
        "conv2_w": rng.normal(0.0, np.sqrt(2.0 / 72), (16, 8, 3, 3)).astype(np.float32),
        "conv2_b": np.zeros(16, dtype=np.float32),
        "bn2_gamma": bn2.gamma,
        "bn2_beta":  bn2.beta,
        "fc1_w": rng.normal(0.0, np.sqrt(2.0 / 784), (32, 16 * 7 * 7)).astype(np.float32),
        "fc1_b": np.zeros(32, dtype=np.float32),
        "fc2_w": rng.normal(0.0, np.sqrt(2.0 / 32), (10, 32)).astype(np.float32),
        "fc2_b": np.zeros(10, dtype=np.float32),
    }
    opt = _AdamUpdater(lr=3.5e-3)
    n_samples = x_train.shape[0]

    for _ in range(epochs):
        perm = rng.permutation(n_samples)
        for start in range(0, n_samples, batch_size):
            idx = perm[start:start + batch_size]
            xb  = x_train[idx]
            yb  = y_train[idx]
            bsz = xb.shape[0]

            # Forward: Conv1 -> BN1 -> ReLU1 -> MaxPool1
            col1 = _im2col_nchw(xb, 3, 3, pad=1, stride=1)
            c1   = (col1 @ params["conv1_w"].reshape(8, -1).T + params["conv1_b"]).reshape(bsz, 28, 28, 8).transpose(0, 3, 1, 2)
            b1   = bn1.forward(c1, training=True)
            r1   = np.maximum(b1, 0.0)
            p1, m1 = _maxpool2x2_forward(r1)

            # Forward: Conv2 -> BN2 -> ReLU2 -> MaxPool2
            col2 = _im2col_nchw(p1, 3, 3, pad=1, stride=1)
            c2   = (col2 @ params["conv2_w"].reshape(16, -1).T + params["conv2_b"]).reshape(bsz, 14, 14, 16).transpose(0, 3, 1, 2)
            b2   = bn2.forward(c2, training=True)
            r2   = np.maximum(b2, 0.0)
            p2, m2 = _maxpool2x2_forward(r2)

            # Forward: Flatten -> FC1 -> ReLU3 -> FC2
            flat   = p2.reshape(bsz, -1)
            fc1    = flat @ params["fc1_w"].T + params["fc1_b"]
            r3     = np.maximum(fc1, 0.0)
            logits = r3 @ params["fc2_w"].T + params["fc2_b"]

            # Backward
            _, dlogits = _cross_entropy_grad(logits, yb)
            dfc2_w = dlogits.T @ r3
            dfc2_b = dlogits.sum(axis=0)
            dr3    = dlogits @ params["fc2_w"]
            dfc1   = dr3 * (fc1 > 0.0)
            dfc1_w = dfc1.T @ flat
            dfc1_b = dfc1.sum(axis=0)

            dp2  = (dfc1 @ params["fc1_w"]).reshape(p2.shape)
            dr2  = _maxpool2x2_backward(dp2, m2, r2.shape)
            db2_out = dr2 * (b2 > 0.0)
            dc2, dbn2_g, dbn2_b = bn2.backward(db2_out)
            dc2_2d = dc2.transpose(0, 2, 3, 1).reshape(-1, 16)
            dconv2_w = (dc2_2d.T @ col2).reshape(params["conv2_w"].shape)
            dconv2_b = dc2_2d.sum(axis=0)
            dcol2 = dc2_2d @ params["conv2_w"].reshape(16, -1)
            dp1   = _col2im_nchw(dcol2, p1.shape, 3, 3, pad=1, stride=1)

            dr1  = _maxpool2x2_backward(dp1, m1, r1.shape)
            db1_out = dr1 * (b1 > 0.0)
            dc1, dbn1_g, dbn1_b = bn1.backward(db1_out)
            dc1_2d = dc1.transpose(0, 2, 3, 1).reshape(-1, 8)
            dconv1_w = (dc1_2d.T @ col1).reshape(params["conv1_w"].shape)
            dconv1_b = dc1_2d.sum(axis=0)

            opt.step(params, {
                "conv1_w": dconv1_w, "conv1_b": dconv1_b, "bn1_gamma": dbn1_g, "bn1_beta": dbn1_b,
                "conv2_w": dconv2_w, "conv2_b": dconv2_b, "bn2_gamma": dbn2_g, "bn2_beta": dbn2_b,
                "fc1_w":   dfc1_w,   "fc1_b":   dfc1_b,
                "fc2_w":   dfc2_w,   "fc2_b":   dfc2_b,
            })

    in_vi  = helper.make_tensor_value_info("input",  TensorProto.FLOAT, [1, 1, 28, 28])
    out_vi = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 10])
    inits  = [
        numpy_helper.from_array(params["conv1_w"],   "conv1_w"),
        numpy_helper.from_array(params["conv1_b"],   "conv1_b"),
        numpy_helper.from_array(bn1.gamma,           "bn1_scale"),
        numpy_helper.from_array(bn1.beta,            "bn1_bias"),
        numpy_helper.from_array(bn1.running_mean,    "bn1_mean"),
        numpy_helper.from_array(bn1.running_var,     "bn1_var"),
        numpy_helper.from_array(params["conv2_w"],   "conv2_w"),
        numpy_helper.from_array(params["conv2_b"],   "conv2_b"),
        numpy_helper.from_array(bn2.gamma,           "bn2_scale"),
        numpy_helper.from_array(bn2.beta,            "bn2_bias"),
        numpy_helper.from_array(bn2.running_mean,    "bn2_mean"),
        numpy_helper.from_array(bn2.running_var,     "bn2_var"),
        numpy_helper.from_array(params["fc1_w"],     "fc1_w"),
        numpy_helper.from_array(params["fc1_b"],     "fc1_b"),
        numpy_helper.from_array(params["fc2_w"],     "fc2_w"),
        numpy_helper.from_array(params["fc2_b"],     "fc2_b"),
    ]
    nodes = [
        helper.make_node("Conv", ["input", "conv1_w", "conv1_b"], ["conv1_out"],
            name="conv_0", kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1]),
        helper.make_node("BatchNormalization", ["conv1_out", "bn1_scale", "bn1_bias", "bn1_mean", "bn1_var"],
            ["bn1_out"], name="bn_0", epsilon=1e-5),
        helper.make_node("Relu", ["bn1_out"], ["relu1_out"], name="relu_0"),
        helper.make_node("MaxPool", ["relu1_out"], ["pool1_out"],
            name="maxpool_0", kernel_shape=[2, 2], strides=[2, 2]),

        helper.make_node("Conv", ["pool1_out", "conv2_w", "conv2_b"], ["conv2_out"],
            name="conv_1", kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1]),
        helper.make_node("BatchNormalization", ["conv2_out", "bn2_scale", "bn2_bias", "bn2_mean", "bn2_var"],
            ["bn2_out"], name="bn_1", epsilon=1e-5),
        helper.make_node("Relu", ["bn2_out"], ["relu2_out"], name="relu_1"),
        helper.make_node("MaxPool", ["relu2_out"], ["pool2_out"],
            name="maxpool_1", kernel_shape=[2, 2], strides=[2, 2]),

        helper.make_node("Flatten", ["pool2_out"], ["flat_out"], name="flatten_0", axis=1),
        helper.make_node("Gemm", ["flat_out", "fc1_w", "fc1_b"], ["fc1_out"], name="gemm_0", transB=1),
        helper.make_node("Relu", ["fc1_out"], ["relu3_out"], name="relu_2"),
        helper.make_node("Gemm", ["relu3_out", "fc2_w", "fc2_b"], ["logits"], name="gemm_1", transB=1),
    ]
    graph = helper.make_graph(nodes, "litenpu_mnist_cnn", [in_vi], [out_vi], inits)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)


# Static INT8 QDQ Quantization & Evaluation --------------------------------------------------------

class _SampleCalibrationReader(CalibrationDataReader):
    def __init__(self, samples: np.ndarray):
        self._samples = [{"input": samples[i:i + 1]} for i in range(samples.shape[0])]
        self._iter    = iter(self._samples)

    def get_next(self):
        return next(self._iter, None)

    def rewind(self):
        self._iter = iter(self._samples)


def _evaluate_onnx(model_path: str, x_test: np.ndarray, y_test: np.ndarray, disable_fusion: bool = False) -> tuple[float, np.ndarray]:
    sess_opts = ort.SessionOptions()
    if disable_fusion:
        # Note: onnxruntime 1.32.0 CPUExecutionProvider's x86 fused QGemm kernel miscomputes
        # Gemm(transB=1) when ActivationSymmetric=True and per_channel=True; disabling ORT graph
        # fusions executes the exact ONNX QDQ node semantics faithfully.
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(model_path, sess_options=sess_opts, providers=["CPUExecutionProvider"])
    logits_list = []
    for i in range(x_test.shape[0]):
        out = sess.run(["logits"], {"input": x_test[i:i + 1]})[0]
        logits_list.append(out[0])
    logits = np.stack(logits_list, axis=0)
    preds  = logits.argmax(axis=1)
    acc    = float((preds == y_test).mean())
    return acc, logits


def build_and_export_mnist_demo(
    output_dir:           str,
    arch:                 str   = "cnn",
    mnist_dir:            str | None = None,
    n_train:              int   = 2000,
    n_test:               int   = 400,
    epochs:               int   = 8,
    batch_size:           int   = 64,
    calib_samples:        int   = 128,
    activation_symmetric: bool  = False,
    per_channel:          bool  = True,
    golden_samples:       int   = 32,
    seed:                 int   = 42,
) -> dict:
    """Train, pre-process, quantize to INT8 QDQ ONNX, and export golden test vectors."""
    if arch not in ("mlp", "cnn"):
        raise ValueError(f"Unsupported arch={arch}; expected 'mlp' or 'cnn'.")

    os.makedirs(output_dir, exist_ok=True)
    if mnist_dir is not None:
        x_train, y_train, x_test, y_test = load_idx_mnist(mnist_dir)
        x_train, y_train = x_train[:max(n_train, calib_samples)], y_train[:max(n_train, calib_samples)]
        x_test, y_test   = x_test[:n_test], y_test[:n_test]
        dataset_source   = f"idx:{mnist_dir}"
    else:
        x_train, y_train, x_test, y_test = generate_mnist28_dataset(n_train=n_train, n_test=n_test, seed=seed)
        dataset_source = "synthetic_mnist28"

    if arch == "mlp":
        raw_model = _train_mlp(x_train, y_train, epochs=epochs, batch_size=batch_size, seed=seed)
    else:
        raw_model = _train_cnn(x_train, y_train, epochs=epochs, batch_size=batch_size, seed=seed)

    raw_path  = os.path.join(output_dir, f"mnist_{arch}_raw_fp32.onnx")
    fp32_path = os.path.join(output_dir, f"mnist_{arch}_fp32.onnx")
    int8_path = os.path.join(output_dir, f"mnist_{arch}_int8_qdq.onnx")

    onnx.save(raw_model, raw_path)
    onnx.checker.check_model(raw_path)

    # Fold Conv+BatchNorm and populate tensor value_info shapes before PTQ.
    quant_pre_process(
        input_model_path    = raw_path,
        output_model_path   = fp32_path,
        skip_symbolic_shape = True,
    )
    onnx.checker.check_model(fp32_path)

    # Static INT8 QDQ quantization (standard ai.onnx ops, symmetric INT8 weights).
    calib_count = min(calib_samples, x_train.shape[0])
    quantize_static(
        model_input     = fp32_path,
        model_output    = int8_path,
        calibration_data_reader = _SampleCalibrationReader(x_train[:calib_count]),
        quant_format    = QuantFormat.QDQ,
        activation_type = QuantType.QInt8,
        weight_type     = QuantType.QInt8,
        per_channel     = per_channel,
        extra_options   = {
            "ActivationSymmetric": activation_symmetric,
            "WeightSymmetric":     True,
        },
    )
    onnx.checker.check_model(int8_path)

    fp32_acc, fp32_logits = _evaluate_onnx(fp32_path, x_test, y_test, disable_fusion=False)
    int8_acc, int8_logits = _evaluate_onnx(int8_path, x_test, y_test, disable_fusion=True)
    top1_agreement        = float((fp32_logits.argmax(axis=1) == int8_logits.argmax(axis=1)).mean())

    # Export golden test bundle for compiler (U1-U3), RTL sim (U4-U5), and on-board check (U6-U7).
    g_count = min(golden_samples, x_test.shape[0])
    golden_npz = os.path.join(output_dir, f"mnist_{arch}_golden.npz")
    np.savez(
        golden_npz,
        inputs_fp32  = x_test[:g_count],
        labels_i64   = y_test[:g_count],
        logits_fp32  = fp32_logits[:g_count],
        logits_qdq   = int8_logits[:g_count],
        preds_qdq_u8 = int8_logits[:g_count].argmax(axis=1).astype(np.uint8),
    )

    report = {
        "arch":                 arch,
        "dataset_source":       dataset_source,
        "n_train":              int(x_train.shape[0]),
        "n_test":               int(x_test.shape[0]),
        "epochs":               epochs,
        "per_channel":          per_channel,
        "activation_symmetric": activation_symmetric,
        "fp32_accuracy":        round(fp32_acc, 4),
        "int8_qdq_accuracy":    round(int8_acc, 4),
        "accuracy_drop":        round(fp32_acc - int8_acc, 4),
        "top1_agreement":       round(top1_agreement, 4),
        "fp32_onnx_path":       fp32_path,
        "int8_qdq_onnx_path":   int8_path,
        "golden_npz_path":      golden_npz,
    }
    report_path = os.path.join(output_dir, f"mnist_{arch}_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    report["report_json_path"] = report_path
    return report


# CLI ----------------------------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="LiteNPU Unit U0: Self-contained MNIST INT8 QDQ ONNX trainer & exporter.")
    parser.add_argument("--arch",           default="cnn", choices=["mlp", "cnn"], help="Demo model architecture.")
    parser.add_argument("--output-dir",     default=str(get_build_dir("mnist_demo")), help="Directory for exported ONNX and golden vectors.")
    parser.add_argument("--mnist-dir",      default=None,        help="Optional path to IDX MNIST dataset directory.")
    parser.add_argument("--n-train",        default=2000, type=int, help="Number of training samples.")
    parser.add_argument("--n-test",         default=400,  type=int, help="Number of evaluation samples.")
    parser.add_argument("--epochs",         default=8,    type=int, help="Training epochs.")
    parser.add_argument("--batch-size",     default=64,   type=int, help="Mini-batch size.")
    parser.add_argument("--calib-samples",  default=128,  type=int, help="Calibration samples for static PTQ.")
    parser.add_argument("--act-symmetric",  action="store_true", help="Use symmetric INT8 activations (zp=0).")
    parser.add_argument("--per-tensor",     action="store_true", help="Use per-tensor weight scales instead of per-channel.")
    parser.add_argument("--golden-samples", default=32,   type=int, help="Number of golden test samples saved to .npz.")
    parser.add_argument("--seed",           default=42,   type=int, help="Random seed.")
    args = parser.parse_args()

    report = build_and_export_mnist_demo(
        output_dir           = args.output_dir,
        arch                 = args.arch,
        mnist_dir            = args.mnist_dir,
        n_train              = args.n_train,
        n_test               = args.n_test,
        epochs               = args.epochs,
        batch_size           = args.batch_size,
        calib_samples        = args.calib_samples,
        activation_symmetric = args.act_symmetric,
        per_channel          = not args.per_tensor,
        golden_samples       = args.golden_samples,
        seed                 = args.seed,
    )
    print(json.dumps(report, indent=2))


__all__ = [
    "build_and_export_mnist_demo",
    "main",
]

if __name__ == "__main__":
    main()
