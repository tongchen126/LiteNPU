#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Compact INT8 QDQ ONNX vision models for the LiteNPU inference demo.

Three deterministic models are provided:

* ``classification`` -- color-aware CNN (Conv/ReLU x3 -> GAP -> Gemm) producing
  ``[1, 4]`` logits over :data:`vision.CLASS_NAMES`.
* ``detection``      -- stride-4 grid CNN (Conv/ReLU x2 -> 3x3 context
  Conv/ReLU -> 1x1 Conv head) producing ``[1, 8, 16, 16]`` NCHW grid logits
  described in :func:`vision.decode_detection`.
* ``segmentation``   -- tiny UNet/FCN (stem/enc/enc -> Resize+Concat ->
  fuse Conv -> Resize+Concat -> 1x1 Conv head) producing ``[1, 4, 64, 64]``
  logits over :data:`vision.SEG_CLASSES`.

All models take a fixed float32 NCHW input ``X = [1, 3, 64, 64]`` (RGB in
``[0, 1]``) and expose a single float32 output ``Y``. Inputs, activations,
weights and biases are explicitly QDQ-quantized for the LiteNPU INT8 tile
engine (input scale 0.01, zero point 0); activations use per-layer QDQ
quantize/dequantize boundaries and constant weights use per-output-channel
symmetric INT8 QDQ with INT32 biases.  The color-sensitive filters are built
analytically from the synthetic-video palette, so no training run or external
dataset is required and the generated models are bit-for-bit deterministic.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np


import onnx
from onnx import helper

from litenpu.common import get_build_dir
from litenpu.model_builders import OnnxQDQGraphBuilder

from .vision import (
    CLASS_NAMES,
    DETECTION_CLASSES,
    DETECTION_CHANNELS,
    DETECTION_GRID,
    MODEL_INPUT_SIZE,
    SEG_CLASSES,
    VISION_TASKS,
)


# Public Model Metadata / Cache ----------------------------------------------------------------------

VISION_MODEL_VERSION: str = "vision-qdq-v2"
DEFAULT_MODEL_FILENAME_SUFFIX: str = "_int8_qdq.onnx"


def _spec(
    *,
    task: str,
    output_shape: tuple[int, ...],
    labels: tuple[str, ...],
    decoder: str,
) -> dict[str, Any]:
    return {
        "task": task,
        "name": f"vision_{task}_int8_qdq",
        "filename": f"{task}{DEFAULT_MODEL_FILENAME_SUFFIX}",
        "input_name": "X",
        "input_shape": (1, 3, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE),
        "output_name": "Y",
        "output_shape": tuple(int(v) for v in output_shape),
        "labels": tuple(labels),
        "classes": tuple(labels),
        "decoder": decoder,
        "version": VISION_MODEL_VERSION,
    }


MODEL_SPECS: dict[str, dict[str, Any]] = {
    "classification": _spec(
        task="classification",
        output_shape=(1, len(CLASS_NAMES)),
        labels=CLASS_NAMES,
        decoder="decode_classification",
    ),
    "detection": _spec(
        task="detection",
        output_shape=(1, DETECTION_CHANNELS, DETECTION_GRID, DETECTION_GRID),
        labels=DETECTION_CLASSES,
        decoder="decode_detection",
    ),
    "segmentation": _spec(
        task="segmentation",
        output_shape=(1, len(SEG_CLASSES), MODEL_INPUT_SIZE, MODEL_INPUT_SIZE),
        labels=SEG_CLASSES,
        decoder="decode_segmentation",
    ),
}


def _validate_task(task: str) -> str:
    if not isinstance(task, str) or task not in MODEL_SPECS:
        raise ValueError(
            f"Unknown vision task {task!r}; expected one of {', '.join(VISION_TASKS)}."
        )
    return task


def default_model_cache_dir() -> Path:
    """Return the default model cache directory (`build/inference_demo/models`)."""
    return get_build_dir("inference_demo", "models")


def _model_stamp(task: str) -> str:
    # Builder inputs are fully deterministic; the stamp embeds the version and
    # task name so stale caches from older builders are rebuilt automatically.
    return f"{VISION_MODEL_VERSION}:{task}"


def build_model_for_task(task: str) -> onnx.ModelProto:
    """Build the ONNX model for ``task`` (``classification``/``detection``/``segmentation``)."""
    _validate_task(task)
    if task == "classification":
        return build_classification_model()
    if task == "detection":
        return build_detection_model()
    return build_segmentation_model()


def ensure_vision_model(
    task: str,
    cache_dir: str | Path | None = None,
    *,
    force_rebuild: bool = False,
) -> Path:
    """Return the path to a cached INT8 QDQ ONNX model, building it when needed.

    The default cache directory is ``build/inference_demo/models`` (resolved via
    :func:`litenpu.common.get_build_dir`).  Output file names follow
    ``<task>_int8_qdq.onnx``.  A sidecar ``.stamp`` file records the builder
    version; stale or missing artifacts are rebuilt atomically.
    """
    task = _validate_task(task)
    out_dir = Path(cache_dir) if cache_dir is not None else default_model_cache_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / MODEL_SPECS[task]["filename"]
    stamp_path = out_dir / f"{task}_int8_qdq.stamp"
    expected_stamp = _model_stamp(task)

    if not force_rebuild and model_path.is_file() and stamp_path.is_file():
        try:
            stamp_lines = stamp_path.read_text(encoding="utf-8").splitlines()
            expected_sha = next(
                (ln.split("=", 1)[1].strip() for ln in stamp_lines[1:] if ln.startswith("sha256=")),
                "",
            )
            if (
                stamp_lines
                and stamp_lines[0].strip() == expected_stamp
                and expected_sha
                and hashlib.sha256(model_path.read_bytes()).hexdigest() == expected_sha
            ):
                return model_path
        except OSError:
            pass

    model = build_model_for_task(task)
    payload = model.SerializeToString()
    tmp_path = model_path.with_suffix(model_path.suffix + ".tmp")
    tmp_path.write_bytes(payload)
    tmp_path.replace(model_path)
    tmp_stamp = stamp_path.with_suffix(stamp_path.suffix + ".tmp")
    tmp_stamp.write_text(f"{expected_stamp}\nsha256={hashlib.sha256(payload).hexdigest()}\n", encoding="utf-8")
    tmp_stamp.replace(stamp_path)
    return model_path


# Quantization / Graph Helpers -----------------------------------------------------------------------

_INPUT_SCALE: float = 0.01
_FEATURE_SCALE: float = 0.008
_WEIGHT_QMAX: float = 127.0


def _const_weight_dq(
    b: OnnxQDQGraphBuilder,
    prefix: str,
    weight: np.ndarray,
    *,
    axis: int = 0,
) -> tuple[str, np.ndarray]:
    """Emit per-output-channel symmetric INT8 ``DequantizeLinear`` weight."""
    w = np.asarray(weight, dtype=np.float32)
    if w.ndim < 2:
        raise ValueError(f"Weight tensor must have at least 2 dims, got {w.shape}.")
    reduce_axes = tuple(i for i in range(w.ndim) if i != axis)
    max_abs = np.max(np.abs(w), axis=reduce_axes) if w.size else np.zeros(w.shape[axis], dtype=np.float32)
    w_scale = np.maximum(max_abs.astype(np.float32) / np.float32(_WEIGHT_QMAX), np.float32(1e-4))
    bshape = [1] * w.ndim
    bshape[axis] = -1
    scale_b = w_scale.reshape(bshape)
    w_q = np.clip(np.rint(w / scale_b), -127, 127).astype(np.int8)
    w_zp = np.zeros(w_scale.shape, dtype=np.int8)

    tag = f"{prefix}_w"
    wq_n = b.const(f"{tag}_q", w_q)
    ws_n = b.const(f"{tag}_s", w_scale)
    wz_n = b.const(f"{tag}_z", w_zp)
    wdq = f"{tag}_dq"
    b.nodes.append(
        helper.make_node(
            "DequantizeLinear",
            [wq_n, ws_n, wz_n],
            [wdq],
            axis=axis,
            name=f"{tag}_dql",
        )
    )
    return wdq, w_scale


def _const_bias_dq(
    b: OnnxQDQGraphBuilder,
    prefix: str,
    bias: np.ndarray,
    *,
    in_scale: float,
    weight_scale: np.ndarray,
) -> str:
    """Emit INT32 bias ``DequantizeLinear`` with ``scale = input_scale * weight_scale``."""
    bias_f = np.asarray(bias, dtype=np.float32).reshape(-1)
    b_scale = np.maximum(
        np.asarray(weight_scale, dtype=np.float64).reshape(-1) * float(in_scale),
        1e-12,
    ).astype(np.float32)
    if b_scale.shape != bias_f.shape:
        raise ValueError(
            f"Bias/weight scale channel mismatch in {prefix}: bias={bias_f.shape}, scale={b_scale.shape}."
        )
    b_q = np.clip(np.rint(bias_f / b_scale), -(1 << 30), (1 << 30)).astype(np.int32)
    b_zp = np.zeros(b_scale.shape, dtype=np.int32)

    tag = f"{prefix}_b"
    bq_n = b.const(f"{tag}_q", b_q)
    bs_n = b.const(f"{tag}_s", b_scale)
    bz_n = b.const(f"{tag}_z", b_zp)
    bdq = f"{tag}_dq"
    b.nodes.append(
        helper.make_node(
            "DequantizeLinear",
            [bq_n, bs_n, bz_n],
            [bdq],
            axis=0,
            name=f"{tag}_dql",
        )
    )
    return bdq


def _add_conv(
    b: OnnxQDQGraphBuilder,
    prefix: str,
    src: str,
    weight: np.ndarray,
    bias: np.ndarray,
    *,
    in_scale: float,
    out_scale: float,
    out_zp: int = -128,
    stride: int = 1,
    pad: int = 1,
    act: str | None = "relu",
) -> str:
    """Add ``Conv`` (+ optional ``Relu``) followed by an activation QDQ boundary."""
    w = np.asarray(weight, dtype=np.float32)
    if w.ndim != 4:
        raise ValueError(f"Conv weight must be 4D [O,I,KH,KW], got {w.shape}.")
    out_c, in_c, kh, kw = w.shape
    wdq, w_scale = _const_weight_dq(b, f"{prefix}_conv", w, axis=0)
    bdq = _const_bias_dq(
        b, f"{prefix}_conv", bias, in_scale=in_scale, weight_scale=w_scale
    )
    raw = f"{prefix}_raw"
    b.nodes.append(
        helper.make_node(
            "Conv",
            [src, wdq, bdq],
            [raw],
            kernel_shape=[int(kh), int(kw)],
            strides=[int(stride), int(stride)],
            pads=[int(pad), int(pad), int(pad), int(pad)],
            dilations=[1, 1],
            group=1,
            name=prefix,
        )
    )
    src_out = raw
    if act == "relu":
        relu_out = f"{prefix}_relu"
        b.nodes.append(helper.make_node("Relu", [raw], [relu_out], name=f"{prefix}_relu"))
        src_out = relu_out
    elif act not in (None, "none"):
        raise ValueError(f"Unsupported conv activation {act!r}.")
    return b.qdq(src_out, f"{prefix}_out", out_scale, out_zp)


def _add_gemm(
    b: OnnxQDQGraphBuilder,
    prefix: str,
    src: str,
    weight_nk: np.ndarray,
    bias: np.ndarray,
    *,
    in_scale: float,
    out_scale: float,
    out_zp: int = 0,
) -> str:
    """Add ``Gemm(transB=1)`` followed by an output QDQ boundary."""
    w = np.asarray(weight_nk, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"Gemm weight must be 2D [N,K], got {w.shape}.")
    wdq, w_scale = _const_weight_dq(b, f"{prefix}_gemm", w, axis=0)
    bdq = _const_bias_dq(
        b, f"{prefix}_gemm", bias, in_scale=in_scale, weight_scale=w_scale
    )
    raw = f"{prefix}_raw"
    b.nodes.append(
        helper.make_node(
            "Gemm",
            [src, wdq, bdq],
            [raw],
            transB=1,
            name=prefix,
        )
    )
    return b.qdq(raw, f"{prefix}_out", out_scale, out_zp)


def _add_resize_nearest_2x(b: OnnxQDQGraphBuilder, prefix: str, src: str, *, dtype: Any = np.float32) -> str:
    """Add integer 2x nearest-neighbour ``Resize`` (``[1,1,2,2]`` scales)."""
    roi_n = b.const(f"{prefix}_roi", np.array([], dtype=dtype))
    scales_n = b.const(f"{prefix}_scales", np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32))
    out = f"{prefix}_out"
    b.nodes.append(
        helper.make_node(
            "Resize",
            [src, roi_n, scales_n],
            [out],
            mode="nearest",
            coordinate_transformation_mode="asymmetric",
            nearest_mode="floor",
            name=prefix,
        )
    )
    return out


def _finalize_checked(
    b: OnnxQDQGraphBuilder,
    task: str,
    output_src: str,
) -> onnx.ModelProto:
    """Finalize with standard ``X``/``Y`` IO, validate with ONNX checker, tag version."""
    spec = MODEL_SPECS[task]
    model = b.finalize(
        spec["input_name"],
        spec["input_shape"],
        output_src,
        spec["output_shape"],
        spec["output_name"],
    )
    model.doc_string = f"LiteNPU {VISION_MODEL_VERSION} {task}"
    onnx.checker.check_model(model)
    return model


# Deterministic Color-Filter Primitives --------------------------------------------------------------

# Synthetic palette in the same RGB [0, 1] convention as the model input.
_PALETTE_RGB = np.asarray(
    (
        (220.0, 55.0, 55.0),    # red_defect
        (55.0, 110.0, 230.0),   # blue_package
        (55.0, 205.0, 95.0),    # green_bottle
    ),
    dtype=np.float32,
) / 255.0

# Contrast projections (R-G/B difference style): ~1.0 on the matching palette
# color and <= 0 on gray background / the other two colors before ReLU.
_COLOR_PROJECTIONS = np.asarray(
    (
        (2.0, -1.0, -1.0),   # red
        (-1.0, -1.0, 2.0),   # blue
        (-1.0, 2.0, -1.0),   # green
    ),
    dtype=np.float32,
)

# conv1 channel allocation: 5 red, 5 blue, 6 green (total 16).
_CONV1_COLOR_OF_CHANNEL: tuple[int, ...] = (0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2)
_RED_IDX: tuple[int, ...] = tuple(i for i, c in enumerate(_CONV1_COLOR_OF_CHANNEL) if c == 0)
_BLUE_IDX: tuple[int, ...] = tuple(i for i, c in enumerate(_CONV1_COLOR_OF_CHANNEL) if c == 1)
_GREEN_IDX: tuple[int, ...] = tuple(i for i, c in enumerate(_CONV1_COLOR_OF_CHANNEL) if c == 2)
_COLOR_IDX_ALL: tuple[tuple[int, ...], ...] = (_RED_IDX, _BLUE_IDX, _GREEN_IDX)


def _spatial_kernel(center: float, neighbor: float) -> np.ndarray:
    """Return a 3x3 kernel with ``center`` at (1,1) and ``neighbor`` elsewhere."""
    k = np.full((3, 3), float(neighbor), dtype=np.float32)
    k[1, 1] = float(center)
    return k


def _color_stem_weights(
    spatial_kernel: np.ndarray,
    *,
    bias_threshold: float = 0.08,
) -> tuple[np.ndarray, np.ndarray]:
    """Build deterministic 3->16 color-filter conv weights/bias.

    Each output channel applies one zero-sum RGB contrast projection convolved
    with ``spatial_kernel``; subtract ``bias_threshold`` before ReLU to reject
    gray/off-palette background noise.
    """
    w = np.zeros((16, 3, 3, 3), dtype=np.float32)
    for oc, cidx in enumerate(_CONV1_COLOR_OF_CHANNEL):
        proj = _COLOR_PROJECTIONS[cidx]  # [3]
        w[oc] = proj[:, None, None] * spatial_kernel[None, :, :]
    bias = np.full((16,), -float(bias_threshold), dtype=np.float32)
    return w, bias


def _channel_copy_weights(
    *,
    in_c: int,
    out_c: int,
    spatial_kernel: np.ndarray,
    second_channels: int = 0,
) -> np.ndarray:
    """Build a channel-preserving conv mapping.

    Output channels ``0..in_c-1`` copy input channels with ``spatial_kernel``.
    If ``second_channels > 0``, the next ``second_channels`` output channels
    copy input channels again (first ``second_channels`` inputs) using the same
    kernel, yielding duplicated spatial response maps.
    """
    w = np.zeros((out_c, in_c, 3, 3), dtype=np.float32)
    for oc in range(min(in_c, out_c)):
        w[oc, oc] = spatial_kernel
    for oc in range(in_c, in_c + second_channels):
        if oc >= out_c:
            break
        w[oc, oc - in_c] = spatial_kernel
    return w


# Classification Model -------------------------------------------------------------------------------

_CLS_HEAD_WEIGHT = 12.0
_CLS_COLOR_BIAS = -0.5
_CLS_EMPTY_BIAS = 1.0


def build_classification_model() -> onnx.ModelProto:
    """Build the compact 4-class color classification CNN (output ``[1, 4]`` logits)."""
    b = OnnxQDQGraphBuilder("vision_classifier_int8_qdq")
    x = b.qdq("X", "in", _INPUT_SCALE, 0)

    stem_w, stem_b = _color_stem_weights(_spatial_kernel(0.6, 0.05))
    c1 = _add_conv(
        b, "c1", x, stem_w, stem_b,
        in_scale=_INPUT_SCALE, out_scale=_FEATURE_SCALE, out_zp=-128,
        stride=2, pad=1, act="relu",
    )

    keep_k = _spatial_kernel(0.6, 0.05)
    c2_w = _channel_copy_weights(in_c=16, out_c=32, spatial_kernel=keep_k, second_channels=16)
    c2 = _add_conv(
        b, "c2", c1, c2_w, np.zeros(32, dtype=np.float32),
        in_scale=_FEATURE_SCALE, out_scale=_FEATURE_SCALE, out_zp=-128,
        stride=2, pad=1, act="relu",
    )

    c3_w = _channel_copy_weights(in_c=32, out_c=32, spatial_kernel=keep_k, second_channels=0)
    c3 = _add_conv(
        b, "c3", c2, c3_w, np.zeros(32, dtype=np.float32),
        in_scale=_FEATURE_SCALE, out_scale=_FEATURE_SCALE, out_zp=-128,
        stride=2, pad=1, act="relu",
    )

    b.nodes.append(helper.make_node("GlobalAveragePool", [c3], ["gap_raw"], name="gap"))
    gap = b.qdq("gap_raw", "gap_out", _FEATURE_SCALE, -128)
    b.nodes.append(helper.make_node("Flatten", [gap], ["flat"], axis=1, name="flatten"))

    head_w = np.zeros((len(CLASS_NAMES), 32), dtype=np.float32)
    head_b = np.full((len(CLASS_NAMES),), _CLS_COLOR_BIAS, dtype=np.float32)
    head_b[0] = _CLS_EMPTY_BIAS
    for cls_id, color_idx in enumerate((_RED_IDX, _BLUE_IDX, _GREEN_IDX), start=1):
        for base in (0, 16):
            for ch in color_idx:
                head_w[cls_id, base + ch] = _CLS_HEAD_WEIGHT
    logits = _add_gemm(
        b, "fc", "flat", head_w, head_b,
        in_scale=_FEATURE_SCALE, out_scale=0.1, out_zp=0,
    )
    return _finalize_checked(b, "classification", logits)


# Detection Model ------------------------------------------------------------------------------------

# Objectness is computed separately per color group so differently sized objects
# (e.g. the 3x2-cell blue carton footprint vs. 3x3-cell red/green footprints)
# produce comparable confidence.  The blue group has 10 channels like red and a
# slightly narrower typical footprint on the 16x16 grid, hence the 1.4x boost.
_DET_OBJ_WEIGHT_RED = 0.12
_DET_OBJ_WEIGHT_BLUE = 0.168
_DET_OBJ_WEIGHT_GREEN = 0.12
_DET_OBJ_BIAS = -0.6
_DET_CLS_WEIGHT = 0.16
_DET_CLS_BIAS = -0.4
# Feature sampling grid point is at pixel 4*gx (frame coordinate 8*gx), so a
# small positive cell-local offset aligns the decoded box centre with the sample.
_DET_DEFAULT_OX = 0.0625
_DET_DEFAULT_OY = 0.0625
_DET_DEFAULT_W = 0.20
_DET_DEFAULT_H = 0.18


def build_detection_model() -> onnx.ModelProto:
    """Build the single-stage 16x16 grid detector (output ``[1, 8, 16, 16]``).

    Architecture: ``Conv 3->16 s2 + ReLU`` (32x32) -> ``Conv 16->32 s2 + ReLU``
    (16x16, color-channel copy) -> ``Conv 32->32 s1 3x3 + ReLU`` (local 3x3
    neighborhood aggregation to peak on the object center) -> ``Conv 32->8 1x1``
    head.  Head channels follow :func:`vision.decode_detection`.
    """
    b = OnnxQDQGraphBuilder("vision_detector_int8_qdq")
    grid = DETECTION_GRID
    n_cls = len(DETECTION_CLASSES)
    assert grid == 16 and n_cls == 3

    x = b.qdq("X", "in", _INPUT_SCALE, 0)

    stem_w, stem_b = _color_stem_weights(_spatial_kernel(0.6, 0.05))
    c1 = _add_conv(
        b, "c1", x, stem_w, stem_b,
        in_scale=_INPUT_SCALE, out_scale=_FEATURE_SCALE, out_zp=-128,
        stride=2, pad=1, act="relu",
    )

    # Center-only 3x3 stride-2 kernel preserves crisp cell-local color samples.
    c2_w = _channel_copy_weights(
        in_c=16, out_c=32, spatial_kernel=_spatial_kernel(1.0, 0.0), second_channels=16
    )
    c2 = _add_conv(
        b, "c2", c1, c2_w, np.zeros(32, dtype=np.float32),
        in_scale=_FEATURE_SCALE, out_scale=_FEATURE_SCALE, out_zp=-128,
        stride=2, pad=1, act="relu",
    )

    # 3x3 neighborhood average peaks on the center cell of odd-sized footprints
    # and gives adjacent equal peaks on 2x3 footprints (merged by per-class NMS).
    c3_w = _channel_copy_weights(
        in_c=32, out_c=32, spatial_kernel=np.full((3, 3), 1.0 / 9.0, dtype=np.float32),
        second_channels=0,
    )
    c3 = _add_conv(
        b, "c3", c2, c3_w, np.zeros(32, dtype=np.float32),
        in_scale=_FEATURE_SCALE, out_scale=_FEATURE_SCALE, out_zp=-128,
        stride=1, pad=1, act="relu",
    )

    head_w = np.zeros((DETECTION_CHANNELS, 32, 1, 1), dtype=np.float32)
    head_b = np.zeros((DETECTION_CHANNELS,), dtype=np.float32)

    # ch0: objectness logit = sum_c w_c * color_channels_c + bias.
    for color_idx, w_obj in zip(
        (_RED_IDX, _BLUE_IDX, _GREEN_IDX),
        (_DET_OBJ_WEIGHT_RED, _DET_OBJ_WEIGHT_BLUE, _DET_OBJ_WEIGHT_GREEN),
    ):
        for base in (0, 16):
            for ch in color_idx:
                head_w[0, base + ch, 0, 0] = w_obj
    head_b[0] = _DET_OBJ_BIAS
    # ch1..3: per-color class logits from that color's channel group.
    for cls_id, color_idx in enumerate((_RED_IDX, _BLUE_IDX, _GREEN_IDX), start=1):
        for base in (0, 16):
            for ch in color_idx:
                head_w[cls_id, base + ch, 0, 0] = _DET_CLS_WEIGHT
        head_b[cls_id] = _DET_CLS_BIAS
    # ch4/5: cell-local centre offset; raw-clamped in decoder.
    head_b[4] = _DET_DEFAULT_OX
    head_b[5] = _DET_DEFAULT_OY
    # ch6/7: normalized box width/height.
    head_b[6] = _DET_DEFAULT_W
    head_b[7] = _DET_DEFAULT_H

    logits = _add_conv(
        b, "head", c3, head_w, head_b,
        in_scale=_FEATURE_SCALE, out_scale=0.02, out_zp=0,
        stride=1, pad=0, act=None,
    )
    return _finalize_checked(b, "detection", logits)


# Segmentation Model ---------------------------------------------------------------------------------

# All stage/channel widths are kept at 32 (a multiple of the 256-bit DMA word,
# i.e. 32 INT8 channels) so both Concat nodes stay hardware-accelerated.
_SEG_BG_BIAS = 1.0
_SEG_BG_COLOR_WEIGHT = -0.075
_SEG_FG_BIAS = -0.6
_SEG_FG_STEM_WEIGHT = 0.4
_SEG_FG_NECK_WEIGHT = 0.06

# 32-channel stem duplicates the 16 color-filter channels once.
_COLOR_IDX_32: tuple[tuple[int, ...], ...] = tuple(
    tuple(ch for base in (0, 16) for ch in (base + i for i in idxs))
    for idxs in (_RED_IDX, _BLUE_IDX, _GREEN_IDX)
)


def build_segmentation_model() -> onnx.ModelProto:
    """Build the tiny FCN/UNet semantic segmentation model (output ``[1, 4, 64, 64]``)."""
    b = OnnxQDQGraphBuilder("vision_segmentation_int8_qdq")

    x = b.qdq("X", "in", _INPUT_SCALE, 0)

    # Stem preserves exact per-pixel color confidence at 64x64 with 32 channels.
    stem_w16, stem_b16 = _color_stem_weights(_spatial_kernel(1.0, 0.0))
    stem_w = np.concatenate([stem_w16, stem_w16], axis=0)
    stem_b = np.concatenate([stem_b16, stem_b16], axis=0)
    stem = _add_conv(
        b, "stem", x, stem_w, stem_b,
        in_scale=_INPUT_SCALE, out_scale=_FEATURE_SCALE, out_zp=-128,
        stride=1, pad=1, act="relu",
    )

    # Encoder: 32ch@64 -> 32ch@32 -> 32ch@16, preserving the color channels.
    enc1_w = _channel_copy_weights(
        in_c=32, out_c=32, spatial_kernel=_spatial_kernel(1.0, 0.0), second_channels=0
    )
    enc1 = _add_conv(
        b, "enc1", stem, enc1_w, np.zeros(32, dtype=np.float32),
        in_scale=_FEATURE_SCALE, out_scale=_FEATURE_SCALE, out_zp=-128,
        stride=2, pad=1, act="relu",
    )

    enc2_w = _channel_copy_weights(
        in_c=32, out_c=32, spatial_kernel=_spatial_kernel(1.0, 0.0), second_channels=0
    )
    enc2 = _add_conv(
        b, "enc2", enc1, enc2_w, np.zeros(32, dtype=np.float32),
        in_scale=_FEATURE_SCALE, out_scale=_FEATURE_SCALE, out_zp=-128,
        stride=2, pad=1, act="relu",
    )

    # Decoder stage 1: 16x16 -> 32x32, concat with enc1 (64ch), fuse to 32ch.
    up1 = _add_resize_nearest_2x(b, "up1", enc2)
    b.nodes.append(helper.make_node("Concat", [enc1, up1], ["cat1_raw"], axis=1, name="cat1"))
    cat1 = b.qdq("cat1_raw", "cat1_out", _FEATURE_SCALE, -128)

    neck_w = np.zeros((32, 64, 3, 3), dtype=np.float32)
    neck_k = _spatial_kernel(0.6, 0.05)
    for oc in range(32):
        # High-resolution enc1 copy dominates; coarse upsampled copy gets a small share.
        neck_w[oc, oc] = neck_k * 0.85
        neck_w[oc, 32 + oc] = neck_k * 0.15
    neck = _add_conv(
        b, "neck", cat1, neck_w, np.zeros(32, dtype=np.float32),
        in_scale=_FEATURE_SCALE, out_scale=_FEATURE_SCALE, out_zp=-128,
        stride=1, pad=1, act="relu",
    )

    # Decoder stage 2: 32x32 -> 64x64, concat with stem (64ch), 1x1 head.
    up2 = _add_resize_nearest_2x(b, "up2", neck)
    b.nodes.append(helper.make_node("Concat", [stem, up2], ["cat2_raw"], axis=1, name="cat2"))
    cat2 = b.qdq("cat2_raw", "cat2_out", _FEATURE_SCALE, -128)

    head_w = np.zeros((len(SEG_CLASSES), 64, 1, 1), dtype=np.float32)
    head_b = np.full((len(SEG_CLASSES),), _SEG_FG_BIAS, dtype=np.float32)
    head_b[0] = _SEG_BG_BIAS
    # Background logit decreases in the presence of any color signal.
    head_w[0, :, 0, 0] = _SEG_BG_COLOR_WEIGHT
    # Foreground classes accumulate their own color channels from stem (0..31)
    # and upsampled neck (32..63).
    for cls_id, color_idxs in enumerate(_COLOR_IDX_32, start=1):
        for ch in color_idxs:
            head_w[cls_id, ch, 0, 0] = _SEG_FG_STEM_WEIGHT
            head_w[cls_id, 32 + ch, 0, 0] = _SEG_FG_NECK_WEIGHT

    logits = _add_conv(
        b, "head", cat2, head_w, head_b,
        in_scale=_FEATURE_SCALE, out_scale=0.05, out_zp=0,
        stride=1, pad=0, act=None,
    )
    return _finalize_checked(b, "segmentation", logits)


__all__ = [
    "VISION_MODEL_VERSION",
    "VISION_TASKS",
    "MODEL_SPECS",
    "default_model_cache_dir",
    "build_classification_model",
    "build_detection_model",
    "build_segmentation_model",
    "build_model_for_task",
    "ensure_vision_model",
]
