#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Feature-compatibility matrix model catalog.

Every row is a *model family* from the public compatibility study
(``doc/20261211_edge_model_feature_matrix.md``) plus the most common edge deployments.
Each row carries:

* the minimum `HWFeature` mask claimed by the study,
* a compact ONNX proxy builder (see :mod:`test.model_matrix.builders`) that preserves the
  operator mix of the family, and
* first-order cost data (MACs, INT8 weight footprint, weighted layer count) used to derive
  the 16x16 @ 133 MHz throughput estimate in :mod:`test.model_matrix.fps`.

The catalog is intentionally data-only; :mod:`test.model_matrix.verify` compiles and simulates
it, and :mod:`test.model_matrix.test_model_matrix` asserts its invariants.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import onnx

from litenpu.common import HWFeature
from test.model_matrix import builders


@dataclass(frozen=True)
class MatrixModel:
    """One row of the feature-compatibility / throughput matrix."""

    name:              str
    family:            str
    reference:         str
    features:          HWFeature
    input_shape:       tuple[int, ...]
    build_fn:          Callable[[], onnx.ModelProto]
    # First-order cost model (canonical reference model, not the simulated proxy) -------------
    macs:              float = 0.0
    params_mb:         float = 0.0
    layers:            int = 0
    efficiency:        float = 0.0
    is_cnn:            bool = False
    w4:                bool = False
    doc_row:           str = ""
    notes:             str = ""

    @property
    def features_expr(self) -> str:
        # Prefer the study's preset names for the bit combinations users actually deploy.
        aliases = {
            0x0: "CORE_BASE",
            0x1: "POINTWISE",
            0x2: "SPATIAL2D",
            0x3: "CNN",
            0x5: "SEQ_TF",
            0x7: "VIT",
            0xB: "CNN+LOWBIT",
            0xD: "SEQ_TF+LOWBIT",
            0xF: "FULL",
        }
        return aliases.get(int(self.features), HWFeature.format_expr(self.features))


def _m(name: str, family: str, reference: str, features: HWFeature, input_shape: tuple[int, ...],
       build_fn: Callable[[], onnx.ModelProto], *, macs: float = 0.0, params_mb: float = 0.0,
       layers: int = 0, efficiency: float = 0.0, is_cnn: bool = False, w4: bool = False,
       doc_row: str = "", notes: str = "") -> MatrixModel:
    return MatrixModel(
        name=name, family=family, reference=reference, features=features,
        input_shape=input_shape, build_fn=build_fn, macs=macs, params_mb=params_mb,
        layers=layers, efficiency=efficiency, is_cnn=is_cnn, w4=w4,
        doc_row=doc_row, notes=notes,
    )


def get_matrix_catalog() -> dict[str, MatrixModel]:
    """Return the ordered `{name: MatrixModel}` compatibility catalog."""
    rows = [
        # --- CORE_BASE / POINTWISE -----------------------------------------------------------
        _m("dlinear_mlp", "mlp", "DLinear / N-BEATS / linear MLP", HWFeature.CORE_BASE,
           (1, 16, 64), builders.build_dlinear_mlp,
           macs=4.5e5, params_mb=0.08, layers=2, efficiency=0.25,
           doc_row="88", notes="Pure Linear/MLP forecaster; GEMM + ReLU only."),
        _m("dlrm_recommender", "recommender", "DLRM / Wide&Deep", HWFeature.POINTWISE,
           (1, 7), builders.build_dlrm_recommender,
           macs=2.0e6, params_mb=0.5, layers=3, efficiency=0.20,
           doc_row="94", notes="Embedding Gather + position Add + MLP; gather is POINTWISE."),

        # --- SPATIAL2D -----------------------------------------------------------------------
        _m("lenet5_mnist", "classification", "LeNet-5 / MNIST-8", HWFeature.SPATIAL2D,
           (1, 1, 16, 16), builders.build_lenet5,
           macs=4.17e5, params_mb=0.06, layers=4, efficiency=0.15, is_cnn=True,
           doc_row="1", notes="Conv/ReLU + MaxPool + FC; canonical 32x32 LeNet MACs."),
        _m("mobilenetv1", "classification", "MobileNetV1", HWFeature.SPATIAL2D,
           (1, 3, 32, 32), builders.build_mobilenetv1,
           macs=569e6, params_mb=4.2, layers=28, efficiency=0.40, is_cnn=True,
           doc_row="4", notes="Depthwise/pointwise stack, ReLU only, no residual."),
        _m("ds_cnn_kws", "speech_kws", "DS-CNN (KWS)", HWFeature.SPATIAL2D,
           (1, 1, 32, 32), builders.build_ds_cnn_kws,
           macs=5.4e6, params_mb=0.03, layers=10, efficiency=0.20, is_cnn=True,
           doc_row="65", notes="Depthwise separable KWS CNN + pooling + FC."),
        _m("vgg16", "classification", "VGG16 / VGG19", HWFeature.SPATIAL2D,
           (1, 3, 32, 32), builders.build_vgg16,
           macs=15.47e9, params_mb=138.0, layers=16, efficiency=0.55, is_cnn=True,
           doc_row="2", notes="3x3 Conv/ReLU stacks + MaxPool + FC; no pointwise ops required."),

        # --- CNN -----------------------------------------------------------------------------
        _m("resnet18", "classification", "ResNet-18 / 34 / 50", HWFeature.CNN,
           (1, 3, 16, 16), builders.build_resnet18_proxy,
           macs=1.818e9, params_mb=11.7, layers=20, efficiency=0.60, is_cnn=True,
           doc_row="3", notes="Residual Add + GAP; the canonical CNN preset workload."),
        _m("mobilenetv2", "classification", "MobileNetV2", HWFeature.CNN,
           (1, 3, 32, 32), builders.build_mobilenetv2_proxy,
           macs=300e6, params_mb=3.5, layers=54, efficiency=0.40, is_cnn=True,
           doc_row="5", notes="Inverted residuals: DWConv + residual Add + ReLU6."),
        _m("mobilenetv3_small", "classification", "MobileNetV3-Small / Large", HWFeature.CNN,
           (1, 3, 32, 32), builders.build_mobilenetv3_proxy,
           macs=56e6, params_mb=2.5, layers=54, efficiency=0.35, is_cnn=True,
           doc_row="6", notes="SE + HardSwish LUT + residual Add."),
        _m("efficientnet_b0", "classification", "EfficientNet-B0..B4", HWFeature.CNN,
           (1, 3, 32, 32), builders.build_efficientnet_b0_proxy,
           macs=390e6, params_mb=5.3, layers=82, efficiency=0.40, is_cnn=True,
           doc_row="8", notes="MBConv + SE + Swish LUT + residual."),
        _m("shufflenetv2", "classification", "ShuffleNetV2 x0.5 / x1.0", HWFeature.CNN,
           (1, 3, 32, 32), builders.build_shufflenetv2_proxy,
           macs=146e6, params_mb=2.3, layers=50, efficiency=0.45, is_cnn=True,
           doc_row="9", notes="Split/identity branches, DWConv and Slice/Concat channel shuffle."),
        _m("densenet121", "classification", "DenseNet-121", HWFeature.CNN,
           (1, 3, 32, 32), builders.build_densenet121_proxy,
           macs=2.87e9, params_mb=8.0, layers=121, efficiency=0.50, is_cnn=True,
           doc_row="11", notes="Dense Concat blocks + transition Conv/AvgPool."),
        _m("squeezenet", "classification", "SqueezeNet1.1", HWFeature.CNN,
           (1, 3, 32, 32), builders.build_squeezenet_proxy,
           macs=0.84e9, params_mb=1.2, layers=18, efficiency=0.50, is_cnn=True,
           doc_row="10", notes="Fire modules: 1x1 squeeze + 1x1/3x3 expand + multi-way Concat."),
        _m("yolov5n", "detection", "YOLOv5n / YOLOv5s", HWFeature.CNN,
           (1, 16, 12, 12), builders.build_yolov5n_proxy,
           macs=4.5e9, params_mb=1.9, layers=60, efficiency=0.45, is_cnn=True,
           doc_row="21", notes="SiLU + Concat + nearest 2x Resize + SPPF; MACs at 640x640."),
        _m("yolov8n", "detection", "YOLOv8n / s / m", HWFeature.CNN,
           (1, 16, 12, 12), builders.build_yolov8n_proxy,
           macs=4.37e9, params_mb=3.2, layers=70, efficiency=0.45, is_cnn=True,
           doc_row="22", notes="Same neck/SPPF primitives as YOLOv5 with anchor-free head; 640x640."),
        _m("yolox_nano", "detection", "YOLOX-Nano / Tiny", HWFeature.CNN,
           (1, 64, 16, 16), builders.build_yolox_nano_proxy,
           macs=0.91e9, params_mb=0.9, layers=40, efficiency=0.40, is_cnn=True,
           doc_row="24", notes="Focus (Slice+Concat) + SiLU + SPP MaxPool cascade; 416x416."),
        _m("ssdlite", "detection", "SSDLite-MobileNetV3", HWFeature.CNN,
           (1, 3, 32, 32), builders.build_ssdlite_proxy,
           macs=0.60e9, params_mb=3.4, layers=60, efficiency=0.40, is_cnn=True,
           doc_row="26", notes="DW backbone + stride-preserving multi-scale heads; 320x320."),
        _m("retinanet_r50", "detection", "RetinaNet-R50 / FCOS-R50", HWFeature.CNN,
           (1, 3, 32, 32), builders.build_retinanet_proxy,
           macs=30.0e9, params_mb=34.0, layers=50, efficiency=0.40, is_cnn=True,
           doc_row="27", notes="ResNet-style backbone + nearest FPN lateral Concat; 800x800 MACs."),
        _m("movenet", "pose", "MoveNet / BlazePose / BlazeFace", HWFeature.CNN,
           (1, 3, 32, 32), builders.build_movenet_proxy,
           macs=0.18e9, params_mb=2.0, layers=30, efficiency=0.40, is_cnn=True,
           doc_row="33", notes="Two-scale DW backbone + nearest fusion + 17-keypoint head."),
        _m("unet_nearest", "segmentation", "U-Net (nearest / conv upsampling)", HWFeature.CNN,
           (1, 3, 16, 16), builders.build_unet_proxy,
           macs=27.5e9, params_mb=31.0, layers=23, efficiency=0.45, is_cnn=True,
           doc_row="38", notes="Encoder/decoder, nearest Resize + skip Concat; 256x256."),
        _m("fastdepth", "depth", "FastDepth", HWFeature.CNN,
           (1, 3, 16, 16), builders.build_fastdepth_proxy,
           macs=0.35e9, params_mb=3.9, layers=40, efficiency=0.35, is_cnn=True,
           doc_row="99", notes="MobileNet encoder + nearest/conv decoder; 224x224."),
        _m("zero_dce", "enhancement", "Zero-DCE / Zero-DCE++", HWFeature.CNN,
           (1, 3, 16, 16), builders.build_zero_dce_proxy,
           macs=0.12e9, params_mb=0.08, layers=7, efficiency=0.30, is_cnn=True,
           doc_row="48", notes="Pure CNN with long skip connections; 256x256."),
        _m("citrinet", "speech_asr", "Citrinet (TDS + SE)", HWFeature.CNN,
           (1, 1, 32, 32), builders.build_citrinet_proxy,
           macs=4.0e9, params_mb=10.0, layers=30, efficiency=0.40, is_cnn=True,
           doc_row="64", notes="Convolutional TDS + SE; approximate MACs for a 30 s utterance."),
        _m("ppocr_det", "ocr", "PP-OCRv4 det (DBNet)", HWFeature.CNN,
           (1, 3, 32, 32), builders.build_ppocr_det_proxy,
           macs=2.0e9, params_mb=4.7, layers=30, efficiency=0.40, is_cnn=True,
           doc_row="54", notes="Conv encoder + nearest FPN decoder + 1-channel probability head; 640x640."),

        # --- SEQ_TF --------------------------------------------------------------------------
        _m("bert_base", "nlp", "BERT-base/large / RoBERTa / ALBERT", HWFeature.SEQ_TF,
           (1, 29, 32), builders.build_bert_base_proxy,
           macs=22.7e9, params_mb=110.0, layers=12, efficiency=0.30,
           doc_row="70", notes="LayerNorm + MHSA + GELU FFN; S=128 canonical MACs."),
        _m("gpt2_small", "nlp", "GPT-2 small", HWFeature.SEQ_TF,
           (1, 29, 32), builders.build_gpt2_proxy,
           macs=31.7e9, params_mb=124.0, layers=12, efficiency=0.30,
           doc_row="75", notes="Learned positions + LayerNorm + causal MHSA + GELU; S=128."),
        _m("t5_small", "nlp", "T5-small / FLAN-T5 / BART-base", HWFeature.SEQ_TF,
           (1, 29, 32), builders.build_t5_proxy,
           macs=15.4e9, params_mb=60.0, layers=12, efficiency=0.30,
           doc_row="76", notes="Additive relative-position bias + encoder/decoder attention; S=128."),
        _m("llama_1b", "llm", "Llama-3.2-1B / TinyLlama / Qwen2.5-0.5B", HWFeature.SEQ_TF,
           (1, 29, 32), builders.build_llama_1b_proxy,
           macs=64e9, params_mb=1000.0, layers=16, efficiency=0.30,
           doc_row="78", notes="RMSNorm + causal MHSA + SwiGLU; UINT8; prefill S=32."),
        _m("smollm2_w4", "llm", "SmolLM2-135M / 360M (W4)", HWFeature.SEQ_TF | HWFeature.LOWBIT,
           (1, 19), builders.build_smollm2_w4_proxy,
           macs=8.6e9, params_mb=67.5, layers=12, efficiency=0.30, w4=True,
           doc_row="77", notes="W4A8 RMSNorm causal decoder with group quant; prefill S=32."),

        # --- VIT -----------------------------------------------------------------------------
        _m("vit_b16", "vision_transformer", "ViT-B/16 / DeiT-Small", HWFeature.VIT,
           (1, 3, 14, 14), builders.build_vit_b16_proxy,
           macs=17.6e9, params_mb=86.0, layers=12, efficiency=0.30,
           doc_row="16", notes="Patch Conv + CLS token + MHSA/MLP; S=197 canonical MACs."),
        _m("convnext_tiny", "classification", "ConvNeXt-Tiny / Small", HWFeature.VIT,
           (1, 3, 16, 16), builders.build_convnext_proxy,
           macs=4.46e9, params_mb=28.0, layers=18, efficiency=0.40, is_cnn=True,
           doc_row="15", notes="7x7 DWConv + LayerNorm (TRANSFORMER) + GELU; 224x224."),
        _m("detr_r50", "detection", "DETR-R50", HWFeature.VIT,
           (1, 3, 32, 32), builders.build_detr_r50_proxy,
           macs=60e9, params_mb=41.0, layers=50, efficiency=0.30,
           doc_row="29", notes="ResNet backbone + transformer encoder; standard (non-deformable) attention."),
        _m("whisper_tiny", "speech_asr", "Whisper-tiny / base / small", HWFeature.VIT,
           (1, 1, 1, 64), builders.build_whisper_proxy,
           macs=3.0e9, params_mb=39.0, layers=16, efficiency=0.30,
           doc_row="61", notes="Conv1d front-end + MHSA encoder/decoder (KV cache path)."),
        _m("wav2vec2_base", "speech", "wav2vec2 / HuBERT / WavLM-base", HWFeature.VIT,
           (1, 1, 1, 400), builders.build_wav2vec2_proxy,
           macs=8.0e9, params_mb=95.0, layers=12, efficiency=0.30,
           doc_row="62", notes="Conv feature extractor (k=10, s=5) + transformer encoder."),
        _m("clip_vit_b32", "multimodal", "CLIP ViT-B/32 (vision tower)", HWFeature.VIT,
           (1, 3, 16, 16), builders.build_clip_vit_proxy,
           macs=4.4e9, params_mb=88.0, layers=12, efficiency=0.30,
           doc_row="85", notes="Coarse patch Conv + CLS token attention + projection."),
        _m("ppocr_rec", "ocr", "PP-OCRv4 rec (SVTR-LCNet)", HWFeature.VIT,
           (1, 1, 32, 64), builders.build_ppocr_rec_proxy,
           macs=0.2e9, params_mb=8.0, layers=20, efficiency=0.30,
           doc_row="55", notes="LCNet conv stem + SVTR transformer blocks + CTC-style per-token head."),
        _m("conformer", "speech_asr", "Conformer (WeNet)", HWFeature.VIT,
           (1, 1, 32, 32), builders.build_conformer_proxy,
           macs=4.0e9, params_mb=12.0, layers=30, efficiency=0.30,
           doc_row="63", notes="Conv subsampling + transformer encoder; approximate 30 s MACs."),
        _m("patchtst", "time_series", "PatchTST", HWFeature.SEQ_TF,
           (1, 7, 64), builders.build_patchtst_proxy,
           macs=0.4e9, params_mb=1.0, layers=6, efficiency=0.30,
           doc_row="89", notes="Channel tokens + series patches + LayerNorm/MHSA; the "
                              "reference study lists VIT, but this graph needs only SEQ_TF."),

        # --- LOWBIT / FULL -------------------------------------------------------------------
        _m("resnet18_w4", "classification", "ResNet-18 W4A8", HWFeature.CNN | HWFeature.LOWBIT,
           (1, 3, 16, 16), builders.build_resnet18_w4_proxy,
           macs=1.818e9, params_mb=5.85, layers=20, efficiency=0.55, is_cnn=True, w4=True,
           doc_row="3 + W4", notes="Residual CNN with packed INT4 weights (per-channel/group quant)."),
        _m("yolov8n_w4", "detection", "YOLOv8n W4A8", HWFeature.CNN | HWFeature.LOWBIT,
           (1, 16, 12, 12), builders.build_yolov8n_w4_proxy,
           macs=4.37e9, params_mb=1.6, layers=70, efficiency=0.45, is_cnn=True, w4=True,
           doc_row="22 + W4", notes="SPPF/nearest neck with W4A8 convolution."),
        _m("vit_w4", "vision_transformer", "Hybrid ViT + W4A8 attention/MLP", HWFeature.FULL,
           (1, 3, 14, 14), builders.build_vit_w4_proxy,
           macs=17.6e9, params_mb=43.0, layers=12, efficiency=0.30, w4=True,
           doc_row="16 + W4", notes="Mixed W8A8/W4A8 ViT exercising FULL = 0x0F."),
    ]
    return {row.name: row for row in rows}


def select_matrix_models(
    *,
    names: list[str] | tuple[str, ...] | None = None,
    families: list[str] | tuple[str, ...] | None = None,
    features: HWFeature | str | int | None = None,
    cnn_only: bool = False,
) -> list[MatrixModel]:
    """Filter the matrix catalog by name / family / feature mask / CNN flag."""
    catalog = get_matrix_catalog()
    if names:
        missing = [n for n in names if n not in catalog]
        if missing:
            raise KeyError(
                f"Unknown matrix model(s) {missing}; available: {sorted(catalog)}"
            )
        items = [catalog[n] for n in names]
    else:
        items = list(catalog.values())

    if families and "all" not in [f.lower() for f in families]:
        wanted = {f.strip().lower() for f in families}
        items = [m for m in items if m.family.lower() in wanted]
    if features is not None:
        mask = HWFeature.parse(features)
        items = [m for m in items if (mask & m.features) == m.features]
    if cnn_only:
        items = [m for m in items if m.is_cnn]
    return items
