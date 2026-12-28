# LiteNPU Video Inference Demos (`demo/app_common/inference/`)

Self-contained Python demos that run quantized models on the LiteNPU FPGA
through **ONNX Runtime** (`onnx/`), **ExecuTorch** (`et/`), or the **direct
`liblitenpu.so` public C API** (`library/`, via Python `ctypes`), render
predictions onto video frames, and optionally display a live Tkinter GUI
(original video on the left, live inference prediction on the right).

The default vision demos now use **real pretrained industrial models** on
**real downloaded sample videos**:

- classification -> **MobileNetV2-12** (ImageNet-1k) on a real bottle-inspection clip
- detection -> **Tiny YOLOv2** (Pascal VOC 20 classes) on a real store-aisle clip
- segmentation -> **Fast-SCNN** (Cityscapes 19 classes) on a real worker-zone clip

All assets are downloaded/quantized once and cached under
`build/inference_demo/real_assets/` (override the base with `--work-dir`).
Cached runtime needs only standard library + NumPy (+ Tkinter for GUI,
ONNX/ONNX Runtime for the ONNX backend, `g++` for the ExecuTorch ctypes
bridge, and a built `liblitenpu.so` for the direct library backend; the direct
library backend also uses the in-repo ONNX compiler/packer to compile source
models into v6 `.pkg.bin` packages on first run). Pass `--synthetic` (or
`--video synthetic`) to run the legacy compact synthetic conveyor demo instead.

---

## 1. Directory layout

```text
demo/app_common/inference/
├── README.md
├── _entry.py                       # direct-script bootstrap + ONNX/ET/library dispatch helper
├── prepare_real_assets.py          # download/convert real videos + build/cache real QDQ models
├── common/                         # backend-independent framework + helpers
│   ├── paths.py                    # repo/hardware-build/plugin discovery
│   ├── hardware.py                 # shared hardware build + HardwareConfig resolution
│   ├── vision_app.py               # shared vision CLI/pipeline/tracker/headless/GUI/reporting
│   ├── video_io.py                 # pure-Python uncompressed AVI reader/writer + PPM/Tk helpers
│   ├── synthetic_video.py          # deterministic industrial conveyor video generator
│   ├── render.py                   # bbox / mask / label overlay drawing (5x7 bitmap font)
│   ├── live_gui.py                 # auto-playing live-inference Tkinter GUI (input | prediction)
│   ├── real_assets.py              # real sample-video download/convert/cache helpers
│   ├── real_models.py              # real pretrained QDQ model build/cache + preprocess/decode/overlay
│   ├── vision.py                   # legacy synthetic class labels, decoders, NMS, palette
│   └── vision_models.py            # legacy compact QDQ ONNX builders + model cache
├── onnx/                           # ONNX Runtime + liblitenpu_ort.so backend
│   ├── session.py                  # partition/cache ONNX, register custom-op plugin
│   ├── runner.py                   # ONNX Runtime VisionBackend adapter (thin)
│   ├── run_classification.py       # video classification -> overlay AVI / live GUI
│   ├── run_detection.py            # object detection -> bbox overlay AVI / live GUI
│   └── run_segmentation.py         # semantic segmentation -> mask overlay AVI / live GUI
├── et/                             # ExecuTorch LiteNPUBackend backend
│   ├── et_bridge.cpp               # C ABI bridge around litenpu::executorch::LiteNPUBackend
│   ├── backend.py                  # build/load ctypes bridge + EtModel wrapper
│   ├── models.py                   # compile/cache ETLT delegate blobs
│   ├── runner.py                   # ExecuTorch VisionBackend adapter (thin)
│   ├── run_classification.py
│   ├── run_detection.py
│   └── run_segmentation.py
└── library/                        # direct liblitenpu.so public C API backend (ctypes)
    ├── backend.py                  # ctypes bindings + LibLitenpuModel wrapper
    ├── models.py                   # compile/cache v6 .pkg.bin packages
    ├── runner.py                   # liblitenpu VisionBackend adapter (thin)
    ├── run_classification.py
    ├── run_detection.py
    └── run_segmentation.py
```

All artifacts (cached real assets, generated videos, models, partitioned
models, ETLT blobs, v6 `.pkg.bin` packages under `lib_models/`, output videos,
bridge shared library) stay under `build/inference_demo/` (override with
`--work-dir`).

---

## 2. Quick start

Assuming the PCIe kernel driver is loaded (`litenpu_npu.ko`, device node
created by the driver) and the target hardware build directory contains
`csr.csv` plus the frontend artifact for each backend: `liblitenpu_ort.so` for
ONNX Runtime, `liblitenpu.a` for the ExecuTorch adapter bridge, and/or
`liblitenpu.so` for the direct C library backend (default auto-discovery:
`build/demo_pcie_xcku5p_16_2_VIT_200M`, or set `LITENPU_DEMO_HW_DIR` /
`--csr-csv` / `--driver-dir`; the direct library backend requires
`liblitenpu.so` in the hardware build directory unless `--library PATH` is
supplied). The ONNX Runtime and ExecuTorch backends execute models through
their respective adapters; the `library/` backend calls the public
`liblitenpu.so` C API directly via Python `ctypes` (its source ONNX model is
compiled with the in-repo compiler and cached as a v6 `.pkg.bin` under
`<work-dir>/lib_models/`). Run from the repository root:

```sh
source env.sh

# Optional: pre-download/convert real videos and build real QDQ models once.
# (Defaults auto-prepare on first run; cached assets are reused offline.)
python3 demo/app_common/inference/prepare_real_assets.py

# ---- ONNX Runtime vision demos (real pretrained models + real videos) ----
# Headless: writes build/inference_demo/out/onnx_<task>_overlay.avi
python3 demo/app_common/inference/onnx/run_classification.py
python3 demo/app_common/inference/onnx/run_detection.py
python3 demo/app_common/inference/onnx/run_segmentation.py

# ---- ONNX Runtime LIVE auto-playing GUI (left input, right live prediction) ----
python3 demo/app_common/inference/onnx/run_classification.py --gui
python3 demo/app_common/inference/onnx/run_detection.py --gui
python3 demo/app_common/inference/onnx/run_segmentation.py --gui

# ---- ExecuTorch (`LiteNPUBackend` + ETLT delegate blob) vision demos ----
python3 demo/app_common/inference/et/run_classification.py
python3 demo/app_common/inference/et/run_detection.py
python3 demo/app_common/inference/et/run_segmentation.py
python3 demo/app_common/inference/et/run_detection.py --gui

# ---- Direct liblitenpu.so public C API (ctypes) vision demos ----
python3 demo/app_common/inference/library/run_classification.py
python3 demo/app_common/inference/library/run_detection.py
python3 demo/app_common/inference/library/run_segmentation.py
python3 demo/app_common/inference/library/run_detection.py --gui
python3 demo/app_common/inference/library/run_classification.py --library build/demo_pcie_xcku5p_16_2_VIT_200M/liblitenpu.so

# ---- Legacy compact synthetic models/clip (no real assets needed) ----
python3 demo/app_common/inference/onnx/run_classification.py --synthetic
python3 demo/app_common/inference/et/run_detection.py --synthetic --max-frames 8
python3 demo/app_common/inference/library/run_segmentation.py --synthetic --max-frames 4


# ---- Headless LIVE GUI smoke tests (Xvfb, auto-close) ----
xvfb-run -a python3 demo/app_common/inference/onnx/run_detection.py \
    --gui --gui-auto-close-ms 4000
xvfb-run -a python3 demo/app_common/inference/et/run_classification.py \
    --gui --gui-auto-close-ms 4000
xvfb-run -a python3 demo/app_common/inference/library/run_detection.py \
    --gui --gui-auto-close-ms 4000
```

Headless vision runs print task-specific prediction info and a summary such as:

```text
[onnx-detection] total_detections=4 last_frame_detections=1 per_class=[person=4]
[onnx-detection] mode=real exec_mode=async backend=onnxruntime device=npu://0 custom_ops=1 async_depth=2 frames=4 avg_infer_ms=111.76 fps=8.9 infer_fps=8.9 elapsed_s=0.45 model=build/inference_demo/real_assets/models/detection_int8_qdq.onnx output=build/inference_demo/out/onnx_detection_overlay.avi
[et-segmentation] mode=real exec_mode=async backend=executorch device=npu://0 delegated=1 blob=build/inference_demo/et_models/real_segmentation.etlt bytes=1547664 async_depth=2 frames=4 avg_infer_ms=24.93 fps=40.1 infer_fps=40.1 elapsed_s=0.10 model=build/inference_demo/real_assets/models/segmentation_int8_qdq.onnx output=build/inference_demo/out/et_segmentation_overlay.avi
[lib-segmentation] mode=real exec_mode=async backend=liblitenpu device=npu://0 package=build/inference_demo/lib_models/real_segmentation.pkg.bin bytes=... model_io=INT8->INT8 async_depth=2 frames=4 avg_infer_ms=... fps=... infer_fps=... elapsed_s=... model=build/inference_demo/real_assets/models/segmentation_int8_qdq.onnx output=build/inference_demo/out/lib_segmentation_overlay.avi
```

Live GUI runs print a summary after the window closes, including live stats:

```text
[onnx-classification] mode=real exec_mode=async backend=onnxruntime device=npu://0 custom_ops=1 gui=live async_depth=1 frames_processed=245 loops_completed=1 avg_infer_ms=18.91 fps=27.1 elapsed_s=9.03 last_info='water bottle 71.6%' model=... output=-
```

### 2.1 Sync vs async execution (default: async)

All three vision backends default to **asynchronous execution**:

```sh
# Default: async, headless pipeline depth 2 (two frames in flight)
python3 demo/app_common/inference/onnx/run_detection.py --max-frames 4

# Legacy sequential/synchronous path (old behavior)
python3 demo/app_common/inference/onnx/run_detection.py --execution-mode sync --max-frames 4
# --exec-mode is an alias:
python3 demo/app_common/inference/et/run_detection.py --exec-mode sync --max-frames 4

# Explicit async depth (1..4, default 2)
python3 demo/app_common/inference/library/run_segmentation.py \
    --execution-mode async --async-depth 2 --max-frames 4
```

- `--execution-mode {async,sync}` (alias `--exec-mode`) selects the path for
  every backend; default `async`, old synchronous behavior available via
  `sync`.
- `--async-depth N` (default `2`, bounded `1..4`) sets the maximum number of
  in-flight frames for the **headless** async pipeline; out-of-range or
  non-integer values are rejected by argparse (usage error, exit code 2). At
  depth 2, frame `i+1` is preprocessed/submitted while frame `i` is still
  running on the NPU; results are still waited, decoded, tracked, overlaid, and
  written in exact frame order, so predictions/AVI output are deterministic and
  identical to sync mode.
- With `--gui`, `--execution-mode async` (the default) uses each backend's
  native async submit/wait path **per displayed frame** (no cross-frame
  pipeline) so the left/right panes, paused stepping, looping, and recorded
  first pass stay synchronized. Startup logs, summaries, and result dicts
  report the effective GUI depth `async_depth=1`.
- Startup logs print `execution_mode=<mode> async_depth=<effective depth>
  gui=<bool>` (effective depth is `1` for sync mode and GUI, otherwise the
  requested headless depth) and summaries print `exec_mode=<mode>`; result
  dictionaries include both `exec_mode`/`execution_mode` and `async_depth`.
  `mode=real`/`mode=synthetic` keeps its existing meaning.
- Timing/fields: per-frame `infer_ms` is the backend inference latency
  (`run()` duration in sync mode; async submission-to-`wait()` completion in
  async mode). Headless summaries and results consistently report
  `avg_infer_ms`, `fps` (observed end-to-end throughput = `frames / elapsed_s`),
  `infer_fps` (`1000 / avg_infer_ms`), and `elapsed_s`; headless results also
  include `frames`, `async_depth`, `exec_mode`/`execution_mode`. GUI summaries
  report `avg_infer_ms`, observed end-to-end `fps`, and `elapsed_s` and results
  include those plus `async_depth=1`; GUI results intentionally do not report
  `infer_fps`. Actual speedup depends on hardware overlap and workload shape
  and is not assumed by the demos.

Output videos are uncompressed 24-bit RGB AVI files (playable in VLC/mpv; the
built-in `common.video_io.VideoReader` also reads them back). If OpenCV or
imageio is installed, `video_io.py` can additionally read other containers.

---

## 3. Real assets: videos, models, licenses and caching

### 3.1 Real sample videos

Three clips from the public Intel IoT DevKit
[`sample-videos`](https://github.com/intel-iot-devkit/sample-videos)
repository (**CC BY 4.0**), trimmed to deterministic 480x270, 150-frame
uncompressed AVI clips:

| Task | Source clip | Source URL | Resolved cached AVI |
|---|---|---|---|
| `classification` | `bottle-detection.mp4` (0.0 s, 29.83 fps) | `https://github.com/intel-iot-devkit/sample-videos/raw/master/bottle-detection.mp4` | `build/inference_demo/real_assets/videos/classification.avi` |
| `detection` | `store-aisle-detection.mp4` (27.5 s, 59.94 fps) | `https://github.com/intel-iot-devkit/sample-videos/raw/master/store-aisle-detection.mp4` | `build/inference_demo/real_assets/videos/detection.avi` |
| `segmentation` | `worker-zone-detection.mp4` (13.0 s, 59.94 fps) | `https://github.com/intel-iot-devkit/sample-videos/raw/master/worker-zone-detection.mp4` | `build/inference_demo/real_assets/videos/segmentation.avi` |

Raw downloaded MP4s live in `build/inference_demo/real_assets/raw_videos/`;
each converted AVI has a `.json` metadata sidecar recording source, fps,
clip start, frame count and license/credit.

Video conversion/trimming uses an optional decoder, normally
`opencv-python-headless` (an `imageio`/`imageio-ffmpeg` fallback also exists in
`real_assets.py`). OpenCV is **only** needed when regenerating a missing or
forced video conversion; once the cached AVI exists, runtime playback and demos
use the dependency-free pure-Python AVI reader and never import OpenCV.

### 3.2 Real pretrained industrial models

Built/quantized once to static INT8-QDQ ONNX and cached under
`build/inference_demo/real_assets/models/`:

| Task | Real pretrained model | Source URL (license) | Input -> output | Cached files |
|---|---|---|---|---|
| `classification` | MobileNetV2-12 (ImageNet-1k, 1000 classes) | `https://github.com/onnx/models/raw/main/validated/vision/classification/mobilenet/model/mobilenetv2-12.onnx` (Apache-2.0, ONNX Model Zoo) | `[1,3,96,96]` -> `[1,1000]` FP32 logits | `classification_int8_qdq.onnx` (~3.7 MiB) + `.json` |
| `detection` | Tiny YOLOv2 (Pascal VOC, 20 classes) | `https://github.com/onnx/models/raw/main/validated/vision/object_detection_segmentation/tiny-yolov2/model/tinyyolov2-8.onnx` (MIT / Public Domain, ONNX Model Zoo) | `[1,3,160,160]` -> `[1,125,5,5]` raw YOLOv2 grid | `detection_int8_qdq.onnx` (~16 MiB) + `.json` |
| `segmentation` | Fast-SCNN (Cityscapes, 19 classes) | `https://s3.ap-northeast-2.wasabisys.com/pinto-model-zoo/228_Fast-SCNN/resources.tar.gz` member `fast_scnn_192x320.onnx` (Apache-2.0, PINTO_model_zoo / Fast-SCNN-pytorch) | `[1,3,96,160]` -> `[1,32,96,160]` logits (channels 0..18 valid) | `segmentation_int8_qdq.onnx` (~1.4 MiB) + `.json` |

Raw upstream models live under `build/inference_demo/real_assets/raw_models/`;
label tables are cached under `build/inference_demo/real_assets/labels/`
(ImageNet 1000, VOC 20, Cityscapes 19 + palette).

`prepare_real_assets.py` (or automatic first-run preparation) downloads the
raw sources, runs 16-frame calibration from the real clip, converts to INT8 QDQ,
and writes metadata sidecars with SHA-256 checksums. Useful options:
`--task classification --task detection`, `--videos-only`, `--models-only`,
`--force-download`, `--force-models`, `--cache-dir DIR`. All runtime code
resolves the cache under `<work-dir>/real_assets` so pre-prepared assets are
reused without re-downloading or re-quantizing.

### 3.3 Real-model constraints and observed live behavior

All three real models compile as **pure HW** packages with
`required_features = 0x3` (`CNN` = `POINTWISE | SPATIAL2D`), so they run on the
default `CNN`/`VIT` bitstreams without CPU fallback layers. Input spatial sizes
were reduced from the upstream defaults to fit the LiteNPU v6 package/plan
limits (single v6 package: `LP_MAX_TEMPLATES=4096`, `LP_MAX_RELOCS=8192`,
<=64 waits/step):

- **MobileNetV2-12**: 224x224 -> **96x96** (1745 templates, 6940 relocs,
  64/64 HW layers); center-crop square preprocessing preserves `water bottle`
  top-1 on the real bottle clip.
- **Tiny YOLOv2**: 416x416 -> **160x160** (1584 templates, 6968 relocs,
  15/15 HW layers); BatchNorm folded into Conv, RGB `0..1` input, explicit
  SAME_UPPER pads. Tiny YOLOv2 was chosen instead of YOLO11n because YOLO11n
  needs an unsupported C2PSA 4D reshape rewrite plus ~15k templates at 320x320
  and 252 steps (>64 waits/step), while Tiny YOLOv2 uses only
  Conv/MaxPool/LeakyReLU and fits the plan (192x160 already exceeds the
  per-step template limit).
- **Fast-SCNN**: 192x320 -> **96x160** (1003 templates, 3977 relocs, 68/68 HW
  layers; 192x320 needs 13279 relocs > 8192). Bilinear Resize layers are
  replaced with hardware ResizeNearest integer scaling + Slice cropping, and
  classifier output is padded 19 -> 32 channels for 32-channel HW alignment;
  decode takes argmax over the first 19 classes.

Observed live latencies on `npu://0` (4-frame headless runs and 4-9 s live GUI
runs, hardware build `demo_pcie_xcku5p_16_2_VIT_200M`):

| Task | ONNX avg_infer_ms | ET avg_infer_ms | Live GUI observed | Typical prediction |
|---|---:|---:|---|---|
| `classification` | ~26 ms | ~25-26 ms | ~27 fps, ~19 ms/frame over loop | `water bottle` (conf ~0.64-0.78) |
| `detection` | ~107-112 ms | ~103-112 ms | ~8 fps | 1 `person` per frame in the tested clip (scores ~0.66-0.69) |
| `segmentation` | ~24-26 ms | ~22-25 ms | ~23-24 fps | `building`/`car`/`person`/`road`/`traffic sign` etc. |

- ONNX partitioning yields `custom_ops=1` (one `LiteNPU::LiteNPUSubgraph`,
  `required_features=3`, zero CPU fallback nodes) and default
  `--fallback-policy auto_cpu`.
- ExecuTorch compiles ETLT delegate blobs via `ensure_et_blob` under
  `build/inference_demo/et_models/real_<task>.etlt`
  (`real_classification.etlt` ~5.2 MiB, `real_detection.etlt` ~16 MiB,
  `real_segmentation.etlt` ~1.5 MiB), executes large outputs such as
  `[1,125,5,5]` and `[1,32,96,160]` through the ctypes bridge, and reports
  `delegated=1`. On tested frames ET raw outputs and decoded
  labels/box coordinates/segmentation masks match the ONNX hardware path
  exactly (`max_raw_output_diff=0`).
- The direct `library/` backend compiles the same source ONNX QDQ graphs into
  v6 `.pkg.bin` packages with `litenpu.compiler.packer.compile_onnx_to_package`
  (cached under `build/inference_demo/lib_models/`: `real_<task>.pkg.bin`) and
  executes them through the public `liblitenpu.so` C API; real models are pure
  HW (`required_features=0x3`) and require no CPU-fallback layers.
- `--model PATH` overrides the model path for the selected mode; the model's
  input/output contract must match the task/mode preprocessing and decoder
  (real: `input` -> `output` shapes above; synthetic: 64x64 legacy contract).

Legacy synthetic demo models remain available with `--synthetic` (see
[§6](#6-legacy-synthetic-demo-models---synthetic)).

---

## 4. Live auto-play GUI

`--gui` opens the reusable **`LiveVideoGUI`** (`common/live_gui.py`) and
performs inference **live on every displayed frame** — it does **not**
pre-render an overlay video first:

- Window title and structured top info bar show the **model name**, **backend**
  (`ONNX Runtime` / `ExecuTorch` / `liblitenpu`), **device URI**, task/mode, and input video
  name/resolution/frame rate/frame count, e.g.
  `Model: MobileNetV2-12 (ImageNet-1k) | Backend: ONNX Runtime | Device: npu://0 | Task: classification (real) | Video: classification.avi (480x270, 150 frames @ 29.83 fps)`.
- Playback starts automatically on open (no clicking Play), loops continuously
  by default, and shows two synchronized 384px-max-side panels:
  - **Left**: `Input Video (live)` (current original frame)
  - **Right**: `Prediction (live inference)` (live overlay drawn by the model callback)
- Bottom controls: **Prev**, **Play/Pause**, **Next**, **Restart**, **Loop**
  checkbox, and auto-play state label; keyboard `Space` toggles play/pause,
  `Escape` closes, `Left`/`Right` step a frame while paused, `r`/`R` restarts.
- Live status line shows model name, observed end-to-end GUI **FPS**, per-frame
  inference ms + average, current frame/total, completed loop count, and the
  latest prediction summary, e.g.
  `Model: MobileNetV2-12 (ImageNet-1k) | FPS: 27.1 | Infer: 26.1 ms (avg 25.4 ms) | Frame: 123/150 | Loop: 1 | Prediction: water bottle 71.6%`.
- Headless mode (no `--gui`) processes the video (default all 150 real frames;
  limit with `--max-frames`) and writes the overlay AVI to
  `build/inference_demo/out/<backend>_<task>_overlay.avi` (or `--output`).
- With `--gui`, no output video is written unless `--output PATH` is explicitly
  passed; then the first live pass is recorded (caller closes the writer after
  the GUI exits, so looping does not grow the file). `--max-frames N` caps the
  total number of live frames processed; otherwise the GUI loops until closed.
- `--gui-auto-close-ms N` closes the GUI automatically after N ms (for
  automated smoke tests under `xvfb-run -a`). Without a display, the GUI raises
  a clear error mentioning `DISPLAY` / `xvfb-run`.
- Closing the window exits the demo cleanly with exit code 0 and prints the
  live summary (`exec_mode`, `async_depth=1`, `frames_processed`,
  `loops_completed`, `avg_infer_ms`, observed end-to-end `fps`, `elapsed_s`,
  `last_info`, and recorded output path when used).

---

## 5. Common CLI options

### 5.1 Vision entry scripts (`onnx/run_*.py`, `et/run_*.py`, `library/run_*.py`)

| Option | Meaning |
|---|---|
| `--video PATH` | Input `.avi` video. Omit for the cached real sample clip for the task; pass `synthetic` to select the legacy synthetic model/clip. |
| `--synthetic` | Use the legacy compact synthetic demo model and generated conveyor clip instead of the real pretrained model/video. |
| `--execution-mode {async,sync}` | Inference execution mode (default: `async`). Alias: `--exec-mode`. `async` uses each backend's native async API (headless pipelines up to `--async-depth` frames; GUI uses native async per frame); `sync` is the legacy sequential `run()` path. |
| `--async-depth N` | Maximum in-flight frames for the headless async pipeline (`1..4`, default `2`). Out-of-range values fail argparse with exit code 2. Ignored in sync/GUI mode (effective depth 1). |
| `--output PATH` | Output overlay AVI. Headless default: `build/inference_demo/out/<backend>_<task>_overlay.avi`. With `--gui`, only written when explicitly provided (records the first live pass). |
| `--gui` | Open the live auto-playing dual-pane Tkinter GUI (continuous loop, per-frame inference). |
| `--gui-auto-close-ms N` | Auto-close the live GUI after N ms (headless smoke tests). |
| `--max-frames N` | Process only the first N frames (headless); with `--gui`, cap total live frames processed. |
| `--model PATH` | Override model: ONNX `.onnx` for `onnx/`; `.etlt` or `.onnx` for `et/`; source ONNX `.onnx` for `library/` (compiled/cached to a v6 package). Must match the selected mode/task contract. |
| `--conf-threshold F`, `--iou-threshold F` | Detection score threshold (0.35) and per-class NMS IoU (0.45); forwarded to real/synthetic decoders. |
| `--seed N` | Seed for synthetic video generation (`--synthetic` / `--video synthetic`). |
| `--csr-csv PATH` | Hardware build directory or `csr.csv` (auto-discovered if omitted). |
| `--plugin PATH` | ONNX only: `liblitenpu_ort.so` (or `$LITENPU_ORT_PLUGIN`). |
| `--driver-dir PATH` | ExecuTorch only: hardware build dir containing `liblitenpu.a` + `csr.csv`. |
| `--library PATH` | Direct library only: explicit `liblitenpu.so` (default: `<hw_dir>/liblitenpu.so`; the hardware build dir must contain it when omitted). |
| `--device URI` | LiteNPU URI (default `npu://0`; empty uses `LITENPU_DEVICE_URI` or probes `npu://` / `baremetal://`). |
| `--fallback-policy {auto_cpu,disabled,force_cpu}` | Compiler/partitioner/runtime fallback policy (default `auto_cpu`; real models are pure HW). |
| `--work-dir PATH` | Scratch/output directory (default `build/inference_demo`; also holds `lib_models/` v6 packages). |
| `--rebuild-bridge`, `--rebuild-blob` | ExecuTorch only: force rebuilding the ctypes bridge shared library or ETLT delegate blob cache. |
| `--rebuild-package` | Direct library only: force recompiling the cached v6 `.pkg.bin` package. |

---

## 6. Legacy synthetic demo models (`--synthetic`)

Passing `--synthetic` (or `--video synthetic`) runs the original compact demo
models on the deterministic 128x128, 12 fps, 48-frame synthetic conveyor clip
(`red_defect`, `blue_package`, `green_bottle`). They take RGB `64x64`, NCHW
float32 in `[0, 1]`, and are quantized INT8 QDQ ONNX graphs cached under
`build/inference_demo/models/`:

| Task | Model structure | Output contract | Required HW features | Package size |
|---|---|---|---|---:|---:|
| `classification` | Compact MobileNet/ResNet-style CNN: `Conv 3→16 s2 → Conv 16→32 s2 → Conv 32→32 s2 → GAP → Flatten → Gemm(32→4)` | `[1, 4]` FP32 logits (`empty`, `red_defect`, `blue_package`, `green_bottle`) | `0x2` (`SPATIAL2D`) | ~44 KB |
| `detection` | Single-stage grid detector: `Conv 3→16 s2 → Conv 16→32 s2 → Conv 32→32 3×3 → Conv 32→8 1×1` on 16×16 grid | `[1, 8, 16, 16]`: obj logit, 3 class logits, cell offsets `ox,oy`, normalized `w,h` | `0x2` (`SPATIAL2D`) | ~44 KB |
| `segmentation` | Tiny U-Net/FCN: stem `Conv 3→32`, two stride-2 convs, nearest `Resize`×2 + `Concat` skips, 1×1 4-class head | `[1, 4, 64, 64]` FP32 logits (`background`, `red_defect`, `blue_package`, `green_bottle`) | `0x3` (`CNN`) | ~106 KB |

Model caching (`common/vision_models.py`) is atomic under
`build/inference_demo/models/` with stamp files; stale or corrupt caches
rebuild automatically. The synthetic mode keeps the legacy `X`/`Y` ONNX input/
output names path working via dynamic model I/O name discovery.

---

## 7. Backend implementation notes

All three backends implement the small `VisionBackend` adapter interface in
`common/vision_app.py` (CLI flags, hardware resolution, model loading). The
shared framework owns argument parsing, real/synthetic input resolution,
preprocessing, decoding, overlay rendering, tracking, headless AVI recording,
live GUI playback, and summary/report formatting. Backend runners contain only
session/blob/package setup and the per-frame `run(model_input)` /
`run_async(model_input)` calls.

### ONNX Runtime (`onnx/`)

- Partitions each ONNX graph with
  `litenpu.adapters.onnxruntime.ep_partitioner.partition_onnx_for_litenpu`
  into a single `com.litenpu::LiteNPUSubgraph` custom-op node, caches the
  partitioned model under `build/inference_demo/partitioned/` keyed by
  model/hardware/policy/device hash.
- Registers `<hw-dir>/liblitenpu_ort.so` on `CPUExecutionProvider` with
  `ORT_DISABLE_ALL`, sets `LITENPU_DEVICE_URI` (and embeds the `device_uri`
  attribute), so all vision computation executes on `npu://0`.
- Input/output names are discovered dynamically from `OrtModel.input_names` /
  `output_names` and fed via `run_feed`: real models use `input`/`output`,
  legacy synthetic models use `X`/`Y`.
- Async mode calls `OrtModel.run_feed_async`/`run_async`, which uses ONNX
  Runtime `InferenceSession.run_async(output_names, input_feed, callback,
  user_data)` with callback exception/error-string propagation and a
  `threading.Event`-backed waitable result. Multiple concurrent async runs on
  the same session are supported (the LiteNPU custom-op kernel checks out a
  per-request execution slot). If native `run_async` is unavailable or rejects
  submission, `OrtModel` transparently falls back to a bounded
  `ThreadPoolExecutor` around synchronous `session.run` with the same waitable
  contract. Sync `run`/`run_feed` are unchanged.

### ExecuTorch (`et/`)

- Compiles ONNX QDQ graphs into `ETLT`-framed ExecuTorch delegate payloads via
  `litenpu.adapters.executorch.aot_partitioner.compile_subgraph_to_delegate_blob`
  cached under `build/inference_demo/et_models/` (real vision models:
  `real_<task>.etlt`; synthetic vision: `<task>.etlt`).
- Executes payloads only through the repo's ExecuTorch backend adapter
  `litenpu::executorch::LiteNPUBackend`
  (`adapters/executorch/litenpu_et_backend.cpp`) via the compiled ctypes
  bridge `et/et_bridge.cpp` (`build/inference_demo/et_bridge/liblitenpu_et_bridge.so`).
  IO metadata is obtained through adapter accessors (`input_info`/`output_info`,
  cached when available, otherwise immutable model query); the bridge makes no
  direct liblitenpu runtime API calls.
- The `.etlt` blob is the exact delegate payload embedded in an ExecuTorch
  `.pte`; real vision outputs match the ONNX LiteNPU hardware path
  (0-diff on tested frames) and report `delegated=1`.
- Async mode extends the bridge with `litenpu_et_bridge_run_async_{f32,i32}`,
  `litenpu_et_bridge_poll`, `litenpu_et_bridge_wait`, and
  `litenpu_et_bridge_cancel` around `LiteNPUBackend::execute_async` /
  `poll` / `wait` / `cancel`. Because the adapter owns async handles in a
  per-calling-thread TLS execution context, `EtModel.run_async` submits work to
  a persistent worker-thread pool (`async_workers`, bounded 1..4) where each
  thread owns its own adapter context; up to `async_workers` frames overlap
  concurrently while `wait()` returns outputs in caller order and the bridge
  remains race-free with thread-local error snapshots. Worker threads are shut
  down and joined before the backend handle is destroyed. Sync `run` is
  unchanged.

### Direct C library (`library/`)

- Compiles each source ONNX QDQ graph into a v6 `PKG_V6` `.pkg.bin` package
  with `litenpu.compiler.packer.compile_onnx_to_package` using the resolved
  `HardwareConfig`, then caches it atomically under
  `build/inference_demo/lib_models/<name>.pkg.bin` with a `.stamp.json`
  sidecar (real vision models: `real_<task>.pkg.bin`; synthetic vision:
  `<task>.pkg.bin`; custom `--model`: ONNX stem). The cache is keyed by source
  model path/mtime/size, `serialize_hw_config_manifest(hw_config)`, and
  fallback policy; cached package headers are validated against `PKG_V6_MAGIC`
  and `--rebuild-package` forces recompilation.
- Loads `<hw_dir>/liblitenpu.so` (or `--library PATH`) through Python
  `ctypes` and calls only the public C API from `driver/include/litenpu.h`
  (`litenpu_open_uri`, `litenpu_close`, `litenpu_strerror`,
  `litenpu_model_cfg_init_default`, `litenpu_model_load_buffer_ex` with
  `litenpu_load_diag_t` diagnostics, `litenpu_model_num_inputs`/`outputs`,
  `litenpu_model_get_input_info`/`output_info`/`get_info`,
  `litenpu_context_cfg_init_default`, `litenpu_model_create_context_ex`,
  `litenpu_context_run`, `litenpu_context_last_error`, and teardown). Model
  and context configs receive the selected `fallback_policy` (`auto_cpu` -> 0,
  `disabled` -> 1, `force_cpu` -> 2), and the model config enables
  `copy_pkg_blob=True`.
- Runtime tensor views are single-input/single-output host FP32 arrays with
  `LITENPU_IO_LAYOUT_LOGICAL` (`scale=0.0`, `zero_point=0`, all-zero
  `byte_strides`), so `litenpu_context_run` performs quantization/dequantization
  and layout mapping from the package's logical IO metadata; outputs are
  returned as float32 NumPy arrays matching the task output shape.
- `--device` defaults to `npu://0`; an empty device URI falls back to
  `LITENPU_DEVICE_URI` or probes `npu://` / `baremetal://` (plus opt-in
  `mock://` when `LITENPU_ALLOW_MOCK_FALLBACK=1`, matching the adapters).
  Errors report the C return code, `litenpu_strerror`, structured load
  diagnostics (cause/required/available bytes), and
  `litenpu_context_last_error` where available.
- Async mode binds `litenpu_context_run_async`, `litenpu_context_poll`,
  `litenpu_context_wait` (with `litenpu_async_handle_t`, 32-byte ABI checked),
  and `litenpu_context_cancel`. `LibLitenpuModel.run_async` checks out a free
  execution context from a lazily grown pool (primary context plus additional
  contexts created from the same loaded model/device, bounded by
  `max_async_contexts`, default 4) so multiple frames can be in flight on
  distinct contexts/cores; each returned `LibAsyncResult` keeps the input/output
  NumPy arrays, tensor views, stats struct, and async handle alive until
  `wait()` completes (looping on `LITENPU_ERR_HAL_TIMEOUT` with the default
  context timeout). `last_stats` and `litenpu_context_last_error` semantics
  match sync execution, and `close()` best-effort cancels/waits pending async
  requests and destroys all pooled contexts before the model/device.

---

## 8. GUI / video internals

- `common/video_io.py` implements uncompressed 24-bit BGR AVI writing/reading
  without OpenCV/PIL (bottom-up rows with 4-byte padding), plus pure-Python
  nearest resize and PPM bytes for Tk `PhotoImage`. Optional `cv2`/`imageio`
  readers are used for other input containers when installed.
- `common/render.py` draws overlays with NumPy and a built-in 5x7 bitmap font;
  callers' input frames are never modified in place.
- `common/real_models.py` provides `preprocess_real_frame`,
  `decode_real_output` (softmax top-5 / YOLOv2 anchors + per-class NMS /
  channel argmax + nearest upsample) and `overlay_real_prediction`.
- `common/synthetic_video.py` generates deterministic 128x128, 12 fps, 48-frame
  clips per task for `--synthetic`.
- `common/live_gui.py` (`LiveVideoGUI`) auto-plays/loops through a reader and
  invokes a per-frame callback returning `(overlay_frame, extra_stats)` where
  `extra_stats` carries `infer_ms` and `info`; callers pass `info_fields`
  (ordered `label -> value` metadata such as Model/Backend/Device/Task/Video)
  for the structured info bar and live model/FPS status line. It uses only
  Tkinter and raises a clear `RuntimeError` when no display is available.

---

## 9. Verification commands

```sh
source env.sh
python3 -m py_compile $(find demo/app_common/inference -name '*.py')
python3 tools/check_layers.py

# Prepare/refresh real cached assets (optional; first run auto-prepares)
python3 demo/app_common/inference/prepare_real_assets.py

# Real models/videos, headless (live npu://0)
python3 demo/app_common/inference/onnx/run_classification.py --max-frames 4
python3 demo/app_common/inference/onnx/run_detection.py --max-frames 4
python3 demo/app_common/inference/onnx/run_segmentation.py --max-frames 4
python3 demo/app_common/inference/et/run_classification.py --max-frames 4
python3 demo/app_common/inference/et/run_detection.py --max-frames 4
python3 demo/app_common/inference/et/run_segmentation.py --max-frames 4

# Legacy synthetic fallback
python3 demo/app_common/inference/onnx/run_classification.py --synthetic --max-frames 4
python3 demo/app_common/inference/et/run_classification.py --synthetic --max-frames 4
python3 demo/app_common/inference/library/run_classification.py --synthetic --max-frames 4 --work-dir build/inference_demo_library_dev
python3 demo/app_common/inference/library/run_detection.py --synthetic --max-frames 4 --work-dir build/inference_demo_library_dev
python3 demo/app_common/inference/library/run_segmentation.py --synthetic --max-frames 4 --work-dir build/inference_demo_library_dev

# LIVE auto-play GUI loop smoke tests (Xvfb; no clicking, auto-close)
xvfb-run -a python3 demo/app_common/inference/onnx/run_classification.py \
    --gui --gui-auto-close-ms 9000
xvfb-run -a python3 demo/app_common/inference/onnx/run_detection.py \
    --gui --gui-auto-close-ms 4000
xvfb-run -a python3 demo/app_common/inference/onnx/run_segmentation.py \
    --gui --gui-auto-close-ms 9000
xvfb-run -a python3 demo/app_common/inference/et/run_classification.py \
    --gui --gui-auto-close-ms 9000
xvfb-run -a python3 demo/app_common/inference/et/run_detection.py \
    --gui --gui-auto-close-ms 4000
xvfb-run -a python3 demo/app_common/inference/et/run_segmentation.py \
    --gui --gui-auto-close-ms 9000
xvfb-run -a python3 demo/app_common/inference/library/run_detection.py \
    --synthetic --gui --max-frames 2 --gui-auto-close-ms 500 \
    --work-dir build/inference_demo_library_dev

# Quick capped GUI smoke test (processes 4 live frames then auto-closes)
xvfb-run -a python3 demo/app_common/inference/onnx/run_detection.py \
    --gui --max-frames 4 --gui-auto-close-ms 1000

```
