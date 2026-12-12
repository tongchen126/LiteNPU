#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Unified deterministic input distribution generator and external real-sample tensor injector."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

import numpy as np

from litenpu.bench.fixtures.mnist.dataset import generate_mnist28_dataset, load_idx_mnist
from litenpu.common import DType
from litenpu.compiler import (
    GraphIR,
    quantize_input_nchw_to_nhwc,
    quantize_input_sequence,
)


# Constants & Sample Container ---------------------------------------------------------------------

CANONICAL_DISTRIBUTIONS: tuple[str, ...] = (
    "uniform",
    "gaussian",
    "boundary",
    "sparse",
    "checkerboard",
    "sinusoidal_ramp",
)


@dataclass(frozen=True)
class InputSample:
    """Single deterministic test input pairing ONNX float32 tensor with optional quantized override."""
    name:       str
    x_fp32:     np.ndarray
    q_override: np.ndarray | None = None
    label:      int | None = None


# Quantization Alignment Helper --------------------------------------------------------------------

def quantize_for_graph(
    graph_ir: GraphIR,
    x_fp32: np.ndarray,
    q_override: np.ndarray | None = None,
) -> np.ndarray:
    """Quantize an ONNX-shaped float32/int32 input into the exact memory layout expected by `litenpu`."""
    in_dt  = graph_ir.input_dtype
    np_dt  = np.int32 if in_dt == DType.INT32 else (np.uint8 if in_dt == DType.UINT8 else np.int8)
    in_shp = tuple(graph_ir.input_nchw_shape)

    if q_override is not None:
        q_arr = np.ascontiguousarray(q_override, dtype=np_dt)
        exp_elems = int(np.prod(in_shp))
        if q_arr.size != exp_elems:
            raise ValueError(
                f"Quantized override size {q_arr.size} does not match expected input size {exp_elems} ({in_shp})."
            )
        return q_arr

    in_is_nchw = graph_ir.input_tensor.orig_nchw_shape is not None
    is_ncl_3d  = (in_is_nchw and len(in_shp) == 3)
    return quantize_input_nchw_to_nhwc(
        x_fp32,
        graph_ir.input_scale,
        graph_ir.input_zp,
        in_dt,
        nchw=(in_is_nchw and not is_ncl_3d),
        ncl_3d=is_ncl_3d,
    )


# Deterministic Synthetic Distribution Generators --------------------------------------------------

def generate_distribution_sample(
    dist_name: str,
    shape: tuple[int, ...],
    in_scale: float,
    in_zp: int,
    in_dtype: DType = DType.INT8,
    seed: int = 1234,
) -> InputSample:
    """Generate a deterministic float32 (or bounded int32 token-ID) input tensor for one named distribution."""
    key       = dist_name.strip().lower()
    dist_salt = sum((idx + 1) * ord(ch) for idx, ch in enumerate(key))
    rng       = np.random.default_rng((int(seed) * 1315423911 + dist_salt) & 0xFFFFFFFF)
    n_elems   = int(np.prod(shape))

    if in_dtype == DType.INT32:
        vocab = max(2, int(round(float(in_scale)))) if float(in_scale) >= 2.0 else 64
        if key == "uniform":
            tok = rng.integers(0, vocab, size=shape, dtype=np.int32)
        elif key == "gaussian":
            raw_g = rng.normal(loc=0.5 * (vocab - 1), scale=0.25 * vocab, size=shape)
            tok   = np.clip(np.rint(raw_g), 0, vocab - 1).astype(np.int32)
        elif key == "boundary":
            pat = np.array([0, vocab - 1, 0, min(1, vocab - 1), max(0, vocab - 2), vocab // 2], dtype=np.int32)
            idx = (np.arange(n_elems, dtype=np.int64) + int(rng.integers(0, len(pat)))) % len(pat)
            tok = pat[idx].reshape(shape)
        elif key == "sparse":
            tok  = np.zeros((n_elems,), dtype=np.int32)
            mask = rng.random(n_elems) < 0.25
            if not np.any(mask):
                mask[0] = True
            tok[mask] = rng.integers(1, vocab, size=int(np.count_nonzero(mask)), dtype=np.int32)
            tok       = tok.reshape(shape)
        elif key == "checkerboard":
            parity = np.indices(shape).sum(axis=0) % 2
            hi_id  = vocab - 1
            lo_id  = min(1, vocab - 1) if vocab > 2 else 0
            tok    = np.where(parity == 0, hi_id, lo_id).astype(np.int32)
        elif key == "sinusoidal_ramp":
            tok = ((np.arange(n_elems, dtype=np.int64) * 7 + (seed % vocab)) % vocab).astype(np.int32).reshape(shape)
        elif key == "zeros":
            tok = np.zeros(shape, dtype=np.int32)
        else:
            raise ValueError(
                f"Unknown distribution {dist_name!r}; expected one of {(*CANONICAL_DISTRIBUTIONS, 'zeros')}."
            )
        tok_c = np.ascontiguousarray(tok, dtype=np.int32)
        return InputSample(
            name       = key,
            x_fp32     = np.ascontiguousarray(tok_c.astype(np.float32)),
            q_override = tok_c,
        )

    qmin, qmax = in_dtype.qmin_qmax
    scale      = float(in_scale) if float(in_scale) > 0.0 else 0.02
    lo_fp      = (qmin - int(in_zp)) * scale
    hi_fp      = (qmax - int(in_zp)) * scale
    span       = max(abs(lo_fp), abs(hi_fp), 4.0 * scale)

    if key == "uniform":
        arr = rng.uniform(0.92 * lo_fp, 0.92 * hi_fp, size=shape).astype(np.float32)
    elif key == "gaussian":
        arr = rng.normal(loc=0.5 * (lo_fp + hi_fp), scale=0.55 * span, size=shape).astype(np.float32)
    elif key == "boundary":
        # Cycles across qmin saturation, qmax saturation, exact zero-point, qmin+1, qmax-1, and alternating extremes.
        pattern = np.array(
            [
                lo_fp - 0.5 * span,
                hi_fp + 0.5 * span,
                0.0,
                (qmin + 1 - int(in_zp)) * scale,
                (qmax - 1 - int(in_zp)) * scale,
                hi_fp + 0.5 * span,
                lo_fp - 0.5 * span,
            ],
            dtype=np.float32,
        )
        idx = (np.arange(n_elems, dtype=np.int64) + int(rng.integers(0, len(pattern)))) % len(pattern)
        arr = pattern[idx].reshape(shape)
    elif key == "sparse":
        # ~85% exact zero-point (`0.0` float) with ~15% non-zero spikes across dynamic range.
        arr  = np.zeros((n_elems,), dtype=np.float32)
        mask = rng.random(n_elems) < 0.15
        if not np.any(mask):
            mask[0] = True
        spikes = rng.uniform(0.95 * lo_fp, 0.95 * hi_fp, size=int(np.count_nonzero(mask))).astype(np.float32)
        arr[mask] = spikes
        arr = arr.reshape(shape)
    elif key == "checkerboard":
        parity = np.indices(shape).sum(axis=0) % 2
        hi_v   = min(hi_fp, 0.85 * span)
        lo_v   = max(lo_fp, -0.85 * span)
        jitter = rng.uniform(-0.08 * span, 0.08 * span, size=shape).astype(np.float32)
        arr    = (np.where(parity == 0, hi_v, lo_v) + jitter).astype(np.float32)
    elif key == "sinusoidal_ramp":
        t    = np.linspace(0.0, 1.0, n_elems, dtype=np.float32)
        ramp = lo_fp * 0.70 + (hi_fp - lo_fp) * 0.70 * t
        wave = 0.28 * span * (
            0.65 * np.sin(2.0 * np.pi * (3.0 * t + 0.13 * (seed % 7))) +
            0.35 * np.cos(2.0 * np.pi * (11.0 * t))
        )
        arr = np.clip(ramp + wave, lo_fp, hi_fp).astype(np.float32).reshape(shape)
    elif key == "zeros":
        arr = np.zeros(shape, dtype=np.float32)
    else:
        raise ValueError(
            f"Unknown distribution {dist_name!r}; expected one of {(*CANONICAL_DISTRIBUTIONS, 'zeros')}."
        )

    return InputSample(name=key, x_fp32=np.ascontiguousarray(arr, dtype=np.float32))


# External & Real-Sample Tensor Injection ----------------------------------------------------------

def _quantized_hw_to_fp32_onnx(
    q_hw: np.ndarray,
    target_shape: tuple[int, ...],
    in_scale: float,
    in_zp: int,
    ncl_3d: bool = False,
) -> np.ndarray:
    """Reconstruct ONNX-layout float32 input from a quantized hardware-layout tensor."""
    deq = (q_hw.astype(np.float32) - float(in_zp)) * float(in_scale)
    if len(target_shape) == 4:
        b, c, h, w = target_shape
        return np.ascontiguousarray(deq.reshape(b, h, w, c).transpose(0, 3, 1, 2), dtype=np.float32)
    if ncl_3d and len(target_shape) == 3:
        b, c, l = target_shape
        return np.ascontiguousarray(deq.reshape(b, l, c).transpose(0, 2, 1), dtype=np.float32)
    return np.ascontiguousarray(deq.reshape(target_shape), dtype=np.float32)


def _adapt_fp32_sample_to_shape(sample_fp32: np.ndarray, target_shape: tuple[int, ...]) -> np.ndarray:
    """Adapt an external 2D/3D/4D float32 sample (e.g. `[1, 1, 28, 28]` MNIST) to `target_shape`."""
    arr = np.asarray(sample_fp32, dtype=np.float32)
    if arr.shape == target_shape:
        return np.ascontiguousarray(arr, dtype=np.float32)

    if len(target_shape) == 4 and arr.ndim == 4:
        b, c_out, h_out, w_out = target_shape
        src = arr[:1]
        y_idx = np.clip((np.arange(h_out) * src.shape[2]) // max(1, h_out), 0, src.shape[2] - 1)
        x_idx = np.clip((np.arange(w_out) * src.shape[3]) // max(1, w_out), 0, src.shape[3] - 1)
        resized = src[:, :, y_idx[:, None], x_idx[None, :]]
        if resized.shape[1] != c_out:
            c_idx = np.arange(c_out) % resized.shape[1]
            resized = resized[:, c_idx, :, :]
        if b > 1:
            resized = np.repeat(resized, b, axis=0)
        return np.ascontiguousarray(resized, dtype=np.float32)

    flat = arr.reshape(-1)
    need = int(np.prod(target_shape))
    if flat.size == 0:
        return np.zeros(target_shape, dtype=np.float32)
    tiled = np.resize(flat, (need,)).astype(np.float32)
    return np.ascontiguousarray(tiled.reshape(target_shape), dtype=np.float32)


def inject_external_samples(
    source: np.ndarray | str | os.PathLike | list[np.ndarray],
    target_shape: tuple[int, ...],
    in_scale: float,
    in_zp: int,
    in_dtype: DType = DType.INT8,
    max_samples: int = 4,
    name_prefix: str = "external",
    allow_adapt: bool = False,
    ncl_3d: bool = False,
) -> list[InputSample]:
    """Convert user-supplied NumPy arrays or `.npy`/`.npz`/`.bin` files into `InputSample` records."""
    labels: np.ndarray | None = None
    np_q_dt = np.uint8 if in_dtype == DType.UINT8 else np.int8
    exp_elems = int(np.prod(target_shape))

    if isinstance(source, list):
        raw_items = [np.asarray(x) for x in source[:max_samples]]
        out: list[InputSample] = []
        for idx, item in enumerate(raw_items):
            out.extend(
                inject_external_samples(
                    item,
                    target_shape = target_shape,
                    in_scale     = in_scale,
                    in_zp        = in_zp,
                    in_dtype     = in_dtype,
                    max_samples  = 1,
                    name_prefix  = f"{name_prefix}_{idx}",
                    allow_adapt  = allow_adapt,
                    ncl_3d       = ncl_3d,
                )
            )
        return out

    if isinstance(source, (str, os.PathLike)):
        path = Path(source).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"External sample file not found: {path}")
        suffix = path.suffix.lower()
        if suffix == ".npy":
            arr = np.load(path)
        elif suffix == ".npz":
            npz = np.load(path)
            if "labels_i64" in npz:
                labels = np.asarray(npz["labels_i64"]).reshape(-1)
            for k in ("inputs_fp32", "inputs_u8", "inputs_i8"):
                if k in npz:
                    arr = np.asarray(npz[k])
                    break
            else:
                arr = np.asarray(npz[list(npz.keys())[0]])
        else:
            raw = path.read_bytes()
            if len(raw) % exp_elems != 0:
                raise ValueError(
                    f"Binary input {path} ({len(raw)}B) is not a multiple of tensor size {exp_elems}B."
                )
            n_avail = min(max_samples, len(raw) // exp_elems)
            arr = np.frombuffer(raw[: n_avail * exp_elems], dtype=np_q_dt).reshape(n_avail, exp_elems)
    else:
        arr = np.asarray(source)

    # Integer inputs are treated as pre-quantized hardware-layout tensors (`q_override`).
    if np.issubdtype(arr.dtype, np.integer):
        if arr.size == exp_elems:
            batches_q = [arr.astype(np_q_dt, copy=False).reshape(-1)]
        elif arr.ndim >= 2 and (arr.size % exp_elems == 0):
            n_b = min(max_samples, arr.size // exp_elems)
            batches_q = [
                arr.reshape(-1)[i * exp_elems : (i + 1) * exp_elems].astype(np_q_dt, copy=False)
                for i in range(n_b)
            ]
        else:
            raise ValueError(
                f"Quantized external array shape {arr.shape} cannot map to target {target_shape}."
            )
        results: list[InputSample] = []
        for idx, q_vec in enumerate(batches_q):
            q_c = np.ascontiguousarray(q_vec, dtype=np_q_dt)
            fp  = _quantized_hw_to_fp32_onnx(q_c, target_shape, in_scale, in_zp, ncl_3d=ncl_3d)
            lbl = int(labels[idx]) if (labels is not None and idx < labels.size) else None
            tag = name_prefix if len(batches_q) == 1 else f"{name_prefix}_{idx}"
            results.append(InputSample(name=tag, x_fp32=fp, q_override=q_c, label=lbl))
        return results

    # Floating-point inputs.
    arr_fp = np.asarray(arr, dtype=np.float32)
    if arr_fp.shape == target_shape:
        batches_fp = [arr_fp]
    elif arr_fp.ndim == len(target_shape) and target_shape[0] == 1 and arr_fp.shape[1:] == target_shape[1:]:
        n_b = min(max_samples, arr_fp.shape[0])
        batches_fp = [arr_fp[i : i + 1] for i in range(n_b)]
    elif arr_fp.ndim == len(target_shape) - 1 and arr_fp.shape == target_shape[1:]:
        batches_fp = [arr_fp[np.newaxis, ...]]
    elif allow_adapt:
        if arr_fp.ndim >= 2 and arr_fp.shape[0] > 1 and target_shape[0] == 1:
            n_b = min(max_samples, arr_fp.shape[0])
            batches_fp = [_adapt_fp32_sample_to_shape(arr_fp[i : i + 1], target_shape) for i in range(n_b)]
        else:
            batches_fp = [_adapt_fp32_sample_to_shape(arr_fp, target_shape)]
    else:
        raise ValueError(
            f"External float32 input shape {arr_fp.shape} does not match target {target_shape} "
            f"(pass allow_adapt=True to resize/tile)."
        )

    samples: list[InputSample] = []
    for idx, x_b in enumerate(batches_fp[:max_samples]):
        lbl = int(labels[idx]) if (labels is not None and idx < labels.size) else None
        tag = name_prefix if len(batches_fp) == 1 else f"{name_prefix}_{idx}"
        samples.append(InputSample(name=tag, x_fp32=np.ascontiguousarray(x_b, dtype=np.float32), label=lbl))
    return samples


def load_mnist_samples(
    target_shape: tuple[int, ...] = (1, 1, 28, 28),
    num_samples: int = 4,
    in_scale: float = 1.0 / 255.0,
    in_zp: int = -128,
    in_dtype: DType = DType.INT8,
    mnist_dir: str | os.PathLike | None = None,
    golden_npz_path: str | os.PathLike | None = None,
    seed: int = 42,
) -> list[InputSample]:
    """Load real/deterministic 28x28 MNIST test digits and adapt them to `target_shape`."""
    if golden_npz_path is not None and Path(golden_npz_path).is_file():
        return inject_external_samples(
            golden_npz_path,
            target_shape = target_shape,
            in_scale     = in_scale,
            in_zp        = in_zp,
            in_dtype     = in_dtype,
            max_samples  = num_samples,
            name_prefix  = "mnist",
            allow_adapt  = True,
        )

    if mnist_dir is not None and Path(mnist_dir).is_dir():
        _, _, x_te, y_te = load_idx_mnist(str(mnist_dir))
    else:
        _, _, x_te, y_te = generate_mnist28_dataset(
            n_train = 10,
            n_test  = max(16, num_samples),
            seed    = seed,
        )

    if in_dtype == DType.INT32:
        vocab = max(2, int(round(float(in_scale)))) if float(in_scale) >= 2.0 else 64
        samples_i32: list[InputSample] = []
        for idx in range(min(num_samples, x_te.shape[0])):
            raw_01  = x_te[idx : idx + 1]
            adapted = _adapt_fp32_sample_to_shape(raw_01, target_shape)
            tok     = np.clip(np.rint(adapted * float(vocab - 1)), 0, vocab - 1).astype(np.int32)
            tok_c   = np.ascontiguousarray(tok, dtype=np.int32)
            lbl     = int(y_te[idx]) if tuple(target_shape) == (1, 1, 28, 28) else None
            samples_i32.append(
                InputSample(
                    name       = f"mnist_{idx}",
                    x_fp32     = np.ascontiguousarray(tok_c.astype(np.float32)),
                    q_override = tok_c,
                    label      = lbl,
                )
            )
        return samples_i32

    qmin, qmax = in_dtype.qmin_qmax
    scale      = float(in_scale) if float(in_scale) > 0.0 else (1.0 / 255.0)
    lo_fp      = (qmin - int(in_zp)) * scale
    hi_fp      = (qmax - int(in_zp)) * scale

    samples: list[InputSample] = []
    for idx in range(min(num_samples, x_te.shape[0])):
        raw_01 = x_te[idx : idx + 1]  # [1, 1, 28, 28] in [0.0, 1.0]
        # Preserve [0.0, 1.0] directly when the model's dynamic range covers [0, 1] (standard MNIST),
        # else affine-map [0.0, 1.0] into [0.85 * lo_fp, 0.85 * hi_fp] so non-MNIST models see full stroke contrast.
        if lo_fp <= 0.05 and hi_fp >= 0.90:
            scaled = raw_01
        else:
            scaled = lo_fp * 0.85 + raw_01 * (hi_fp - lo_fp) * 0.85
        adapted = _adapt_fp32_sample_to_shape(scaled, target_shape)
        lbl = int(y_te[idx]) if tuple(target_shape) == (1, 1, 28, 28) else None
        samples.append(InputSample(name=f"mnist_{idx}", x_fp32=adapted, label=lbl))
    return samples


def generate_input_suite(
    shape: tuple[int, ...],
    in_scale: float,
    in_zp: int,
    in_dtype: DType = DType.INT8,
    distributions: tuple[str, ...] | list[str] = CANONICAL_DISTRIBUTIONS,
    seed: int = 1234,
    external_samples: np.ndarray | str | os.PathLike | list[InputSample] | None = None,
    mnist_samples: int = 0,
) -> list[InputSample]:
    """Assemble a list of `InputSample`s combining synthetic distributions and real/external inputs."""
    suite: list[InputSample] = []
    for idx, dist in enumerate(distributions):
        key = dist.strip().lower()
        if key == "mnist":
            suite.extend(
                load_mnist_samples(
                    target_shape = shape,
                    num_samples  = max(1, mnist_samples or 2),
                    in_scale     = in_scale,
                    in_zp        = in_zp,
                    in_dtype     = in_dtype,
                    seed         = seed + idx,
                )
            )
        else:
            suite.append(
                generate_distribution_sample(
                    dist_name = key,
                    shape     = shape,
                    in_scale  = in_scale,
                    in_zp     = in_zp,
                    in_dtype  = in_dtype,
                    seed      = seed + idx * 97,
                )
            )

    if mnist_samples > 0 and not any(d.strip().lower() == "mnist" for d in distributions):
        suite.extend(
            load_mnist_samples(
                target_shape = shape,
                num_samples  = mnist_samples,
                in_scale     = in_scale,
                in_zp        = in_zp,
                in_dtype     = in_dtype,
                seed         = seed + 777,
            )
        )

    if external_samples is not None:
        if isinstance(external_samples, list) and all(isinstance(s, InputSample) for s in external_samples):
            suite.extend(external_samples)
        else:
            suite.extend(
                inject_external_samples(
                    external_samples,
                    target_shape = shape,
                    in_scale     = in_scale,
                    in_zp        = in_zp,
                    in_dtype     = in_dtype,
                    allow_adapt  = True,
                )
            )
    return suite
