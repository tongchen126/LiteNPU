# Locally Verified ONNX Models

This directory collects the 41 compact ONNX proxy models from the verified feature-compatibility
matrix (`docs/feature_compatibility_matrix.md`, produced by `test/model_matrix/`). Each model is
grouped by its minimum required `HWFeature` preset (the smallest mask that compiles the graph with
all compute layers hardware-accelerated). See `manifest.json` for per-model metadata, input shapes,
proxy builders, and verification notes.

| Directory | `--features` requirement | Mask | Count | Models |
|---|---|---:|---:|---|
| `CORE_BASE/` | `CORE_BASE` | `0x0` | 1 | `dlinear_mlp` |
| `POINTWISE/` | `POINTWISE` | `0x1` | 1 | `dlrm_recommender` |
| `SPATIAL2D/` | `SPATIAL2D` | `0x2` | 4 | `ds_cnn_kws`, `lenet5_mnist`, `mobilenetv1`, `vgg16` |
| `CNN/` | `CNN` | `0x3` | 18 | `citrinet`, `densenet121`, `efficientnet_b0`, `fastdepth`, `mobilenetv2`, `mobilenetv3_small`, `movenet`, `ppocr_det`, `resnet18`, `retinanet_r50`, `shufflenetv2`, `squeezenet`, `ssdlite`, `unet_nearest`, `yolov5n`, `yolov8n`, `yolox_nano`, `zero_dce` |
| `SEQ_TF/` | `SEQ_TF` | `0x5` | 5 | `bert_base`, `gpt2_small`, `llama_1b`, `patchtst`, `t5_small` |
| `VIT/` | `VIT` | `0x7` | 8 | `clip_vit_b32`, `conformer`, `convnext_tiny`, `detr_r50`, `ppocr_rec`, `vit_b16`, `wav2vec2_base`, `whisper_tiny` |
| `CNN_LOWBIT/` | `CNN+LOWBIT` | `0xB` | 2 | `resnet18_w4`, `yolov8n_w4` |
| `SEQ_TF_LOWBIT/` | `SEQ_TF+LOWBIT` | `0xD` | 1 | `smollm2_w4` |
| `FULL/` | `FULL` | `0xF` | 1 | `vit_w4` |

Notes:
- Directory names use `_` instead of `+`: `CNN_LOWBIT` = `CNN+LOWBIT`, `SEQ_TF_LOWBIT` = `SEQ_TF+LOWBIT`.
- The models are compact architecture proxies, not full pretrained checkpoints.
- Regenerate this directory with `python3 test/onnx_models/download_models.py`.
- `manifest.json` is repository-tracked baseline metadata (not ignored; repo-relative paths only) and is the default catalog input for `test/profiling/`.
- `*.onnx` is ignored by the repo `.gitignore`; these files are local working copies.
