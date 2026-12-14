# Throughput Estimation on the 16×16 @ 133 MHz Reference Array

This note documents the first-order performance model used by
[`test/model_matrix/fps.py`](../test/model_matrix/fps.py) and printed by
`python3 test/model_matrix/run_matrix.py --throughput`. It exists so model owners can compare
feature sets and model families on a common, transparent basis. Sections 1–4 are **engineering
estimates, not benchmark results**; section 5 records separately measured reference-silicon results,
and section 6 shows how to reproduce them.

---

## 1. Reference configuration

| Parameter | Value | Source |
|---|---|---|
| Array | `SIMD_K = 16`, `LANES_N = 16` | single engine at the 16×16 reference geometry |
| MACs per cycle (W8A8) | `16 × 16 = 256` | `simd_k * lanes_n` |
| MACs per cycle (W4A8) | `512` | `WeightUnpacker` 2×-K path |
| Clock | 133 MHz | reference estimation constraint (`133e6` Hz) |
| W8A8 peak | `68.096 GOPS` (1 MAC = 2 ops) | `2 × 256 × 133e6` |
| W4A8 peak | `136.192 GOPS` | `2 × 512 × 133e6` |
| Weight/activation bandwidth | `1.35 GiB/s` | measured 128-bit LiteDRAM NativePort on the reference board |
| Tile geometry | `16×16×16` | `HardwareConfig` default |

The array peak is the compute ceiling. Whole-model throughput is lower because of tile padding,
small/irregular layers, depthwise under-utilization, DMA stalls, CPU dispatch, cache maintenance,
and I/O.

> **Estimation geometry ≠ verification geometry.** Every number in this note is computed for a
> single **16×16 @ 133 MHz** array. The 0-ULP simulation evidence in
> [`feature_compatibility_matrix.md`](feature_compatibility_matrix.md) was produced earlier on the
> **8×8 @ 100 MHz** configuration (`SIMD_K=8`, `LANES_N=8`, same 16×16×16 tile) and was not re-run;
> only the analytical throughput model was rescaled. Per-family efficiency factors are unchanged,
> because they describe tile padding, depthwise/SE under-utilization and attention bubbles rather
> than array width.

---

## 2. Model

For a model with `MACs` multiply-accumulates and `W` bytes of weights:

```text
peak_macs_s = simd_k * lanes_n * clock_hz * (2 if W4A8 else 1)

t_compute  = MACs / (peak_macs_s * efficiency)
t_weights  = W / weight_bandwidth
t_overhead = fixed_us + layers * per_layer_us

t_total    = max(t_compute, t_weights) + t_overhead
FPS        = 1 / t_total
```

- `efficiency` is a per-family **MAC-array utilization** assumption. It combines tile padding,
  depthwise/SE under-utilization and attention/normalization bubbles. The defaults are calibrated
  against the repository's silicon measurements (10.5–11.7 GOPS *busy* on an 8×8 array at
  100 MHz, i.e. ~80 % array utilization on well-formed tiles), then reduced for whole-model
  behavior. The same factors are carried over unchanged to the 16×16 @ 133 MHz estimation array.
- `fixed_us = 100 µs` and `per_layer_us = 20 µs` approximate session entry, CPU tile dispatch and
  cache maintenance. They only matter for very small models.
- The default bandwidth `1.35 GiB/s` reflects the reference DDR2 board measured at 100 MHz and is
  kept conservative for the 133 MHz estimate. It only moves the bound for weight-heavy, low-MAC
  rows (e.g. DLRM); wider DDR4/PCIe boards will shift that limit, not the compute-bound CNNs.
- `ideal_fps` in the table is `peak_macs_s / MACs`, i.e. 100 % utilization with zero overhead —
  a useful upper bound, not a prediction. At 16×16 @ 133 MHz the W8A8 array peak is
  `256 × 133e6 = 34.048e9 MAC/s` (`68.096 GOPS`), the W4A8 peak is `68.096e9 MAC/s`
  (`136.192 GOPS`).

The model is intentionally simple. It does **not** model: I/O copies, framework boundaries,
pre/post-processing (resize, NMS, tokenizer, sampling), CPU fallback layers, multi-core
scheduling, or quantization accuracy.

---

## 3. Estimated throughput (16×16 array @ 133 MHz)

`FPS` is reported for CNN/vision models; language models are additionally given a decode
`tok/s` estimate (`2 × parameters` MACs per token). `—` means the row is not an image model.
| Model (reference family) | Features | MACs (G) | Weights (MiB) | Eff. | Ideal inf/s | Est. FPS / inf·s⁻¹ | Est. decode tok/s |
|---|---|---:|---:|---:|---:|---:|---:|
| DLinear / N-BEATS | `CORE_BASE` | 0.00045 | 0.1 | 0.25 | 75,662 | 5,054 | — |
| DLRM / Wide&Deep | `POINTWISE` | 0.002 | 0.5 | 0.20 | 17,024 | 1,917 | — |
| LeNet-5 / MNIST-8 | `SPATIAL2D` | 0.00042 | 0.1 | 0.15 | 81,650 | 3,822 | — |
| MobileNetV1 | `SPATIAL2D` | 0.569 | 4.2 | 0.40 | 59.84 | 23.56 | — |
| DS-CNN (KWS) | `SPATIAL2D` | 0.0054 | 0.0 | 0.20 | 6,305 | 914.91 | — |
| VGG16 | `SPATIAL2D` | 15.470 | 138.0 | 0.55 | 2.20 | 1.21 | — |
| ResNet-18 | `CNN` | 1.818 | 11.7 | 0.60 | 18.73 | 11.17 | — |
| MobileNetV2 | `CNN` | 0.300 | 3.5 | 0.40 | 113.49 | 43.09 | — |
| MobileNetV3-Small | `CNN` | 0.056 | 2.5 | 0.35 | 608.00 | 170.09 | — |
| EfficientNet-B0 | `CNN` | 0.390 | 5.3 | 0.40 | 87.30 | 32.92 | — |
| ShuffleNetV2 x1.0 | `CNN` | 0.146 | 2.3 | 0.45 | 233.21 | 94.08 | — |
| DenseNet-121 | `CNN` | 2.870 | 8.0 | 0.50 | 11.86 | 5.84 | — |
| SqueezeNet1.1 | `CNN` | 0.840 | 1.2 | 0.50 | 40.53 | 20.08 | — |
| MoveNet / BlazePose | `CNN` | 0.180 | 2.0 | 0.40 | 189.16 | 71.86 | — |
| RetinaNet-R50 / FCOS-R50 | `CNN` | 30.000 | 34.0 | 0.40 | 1.13 | 0.45 | — |
| PP-OCRv4 det (DBNet) | `CNN` | 2.000 | 4.7 | 0.40 | 17.02 | 6.78 | — |
| YOLOv5n (640²) | `CNN` | 4.500 | 1.9 | 0.45 | 7.57 | 3.39 | — |
| YOLOv8n (640²) | `CNN` | 4.370 | 3.2 | 0.45 | 7.79 | 3.49 | — |
| YOLOX-Nano (416²) | `CNN` | 0.910 | 0.9 | 0.40 | 37.42 | 14.77 | — |
| SSDLite-MobileNetV3 (320²) | `CNN` | 0.600 | 3.4 | 0.40 | 56.75 | 22.05 | — |
| U-Net (256²) | `CNN` | 27.500 | 31.0 | 0.45 | 1.24 | 0.56 | — |
| FastDepth (224²) | `CNN` | 0.350 | 3.9 | 0.35 | 97.28 | 33.04 | — |
| Zero-DCE (256²) | `CNN` | 0.120 | 0.1 | 0.30 | 283.73 | 83.42 | — |
| Citrinet (30 s) | `CNN` | 4.000 | 10.0 | 0.40 | 8.51 | 3.40 | — |
| ConvNeXt-Tiny (224²) | `VIT` | 4.460 | 28.0 | 0.40 | 7.63 | 3.05 | — |
| ResNet-18 W4A8 | `CNN+LOWBIT` | 1.818 | 5.8 | 0.55 | 37.46 | 20.39 | — |
| YOLOv8n W4A8 (640²) | `CNN+LOWBIT` | 4.370 | 1.6 | 0.45 | 15.58 | 6.94 | — |
| BERT-base (S=128) | `SEQ_TF` | 22.700 | 110.0 | 0.30 | 1.50 | 0.45 | — |
| GPT-2 small (S=128) | `SEQ_TF` | 31.700 | 124.0 | 0.30 | 1.07 | 0.32 | — |
| T5-small (S=128) | `SEQ_TF` | 15.400 | 60.0 | 0.30 | 2.21 | 0.66 | — |
| Llama-3.2-1B (prefill S=32) | `SEQ_TF` | 64.000 | 1000.0 | 0.30 | 0.53 | 0.16 | 4.87 |
| SmolLM2-135M W4 (prefill S=32) | `SEQ_TF+LOWBIT` | 8.600 | 67.5 | 0.30 | 7.92 | 2.37 | 72.16 |
| ViT-B/16 (224²) | `VIT` | 17.600 | 86.0 | 0.30 | 1.93 | 0.58 | — |
| DETR-R50 | `VIT` | 60.000 | 41.0 | 0.30 | 0.57 | 0.17 | — |
| Whisper-tiny (30 s) | `VIT` | 3.000 | 39.0 | 0.30 | 11.35 | 3.40 | — |
| wav2vec2-base (10 s) | `VIT` | 8.000 | 95.0 | 0.30 | 4.26 | 1.28 | — |
| CLIP ViT-B/32 (vision tower) | `VIT` | 4.400 | 88.0 | 0.30 | 7.74 | 2.32 | — |
| PP-OCRv4 rec (SVTR) | `VIT` | 0.200 | 8.0 | 0.30 | 170.24 | 49.80 | — |
| Conformer (WeNet) | `VIT` | 4.000 | 12.0 | 0.30 | 8.51 | 2.55 | — |
| PatchTST | `SEQ_TF` | 0.400 | 1.0 | 0.30 | 85.12 | 25.39 | — |
| Hybrid ViT W4A8 | `FULL` | 17.600 | 43.0 | 0.30 | 3.87 | 1.16 | — |

### Reading the numbers

- **Small CNNs are overhead-bound in practice.** LeNet/MNIST and DLRM show thousands of inf/s in
  the model, but a real deployment will be limited by driver round-trips, sensor I/O and
  pre/post-processing. Treat anything above ~1,000 inf/s as "the CNN is not the bottleneck".
- **ResNet-18, MobileNetV2/V3, EfficientNet-B0 and YOLO-n** are the most useful comparison points
  on this array: ~11 FPS, ~43 FPS, ~170 FPS, ~33 FPS and ~3.5 FPS respectively.
- **W4A8 roughly doubles the compute ceiling** (ResNet-18: 11.17 → 20.39 inf/s estimated) while
  halving weight storage. The benefit shrinks for memory/overhead-bound models.
- **VGG16 and U-Net are compute-bound** and need a wider array or higher clock for interactive
  rates on this device.
- **LLM decode on a 256-MAC array is still slow.** A 1B INT8 model at ~4.9 tok/s and a 135M W4
  model at ~72 tok/s follow directly from `2 × params` MACs per token; batched prefill and larger
  arrays are the levers.

---

## 4. Tile-padding efficiency

Tile utilisation is the fraction of **tile-padded** MAC slots that perform useful model work. For a
single GEMM layer lowered onto a `TM × TN × TK` tile:

```text
useful MACs / padded MAC slots
= (M × N × K) / (ceil(M/TM)·TM × ceil(N/TN)·TN × ceil(K/TK)·TK)
```

One `13×10×11` GEMM (`1430` MACs) on a `16×16×16` tile (`4096` slots) therefore reaches
`1430 / 4096 ≈ 34.9 %` useful slots, before any memory, dispatch or sub-tile effect; layers whose
`M`, `N` and `K` align to the tile approach 100 %. Small batch sizes, odd channel counts and
depthwise/SE patterns are the main reason the per-family `efficiency` factors above sit well below
the array peak. The compiler summary and the hardware runners report logical and tile-padded
operation counts separately — compare against the padded count, not the ideal one.

For the reference array the array peak itself is `SIMD_K × LANES_N` MACs/cycle. At `SIMD_K=8`,
`LANES_N=8`, 100 MHz this is 64 MAC/cycle (`12.8 GOPS` INT8), and the `LOWBIT` W4A8 path reaches
128 MAC/cycle (`25.6 GOPS`) with half-size weights. Measured silicon ran at 85–91 % (W8A8) and
54–56 % (W4A8) of those array peaks.

---

## 5. Measured reference results (XC7K70T)

These are **end-to-end measurements** on the reference XC7K70T SoC at 100 MHz, each workload built
once with `CORE_BASE` only and once with the feature set that maps its operators into hardware:

| Workload | `CORE_BASE` | Mapped feature set | Measured E2E | Speedup |
|---|---:|---|---:|---:|
| ResNet backbone | 30.46 ms | `CNN` | 5.56 ms | 5.47× |
| MobileNetV3-SE | 32.21 ms | `CNN` | 4.20 ms | 7.67× |
| YOLOv8 SPPF head | 13.03 ms | `CNN+LOWBIT` | 4.54 ms | 2.87× |
| 2-layer BERT (`S=37`) | 153.12 ms | `SEQ_TF` | 11.40 ms | 13.44× |
| 2-layer LLaMA (`UINT8`) | 135.02 ms | `SEQ_TF` | 11.93 ms | 11.32× |
| ViT-Tiny (`S=50`) | 98.89 ms | `VIT` | 10.79 ms | 9.16× |

The `CORE_BASE` column still executes the graph, so it is not a "no accelerator" baseline: the
speedup measures the value of the optional feature blocks for that workload. One board, one
bitstream per feature set, one benchmark workload each — these are examples, not a prediction for a
different ONNX export, board, clock, memory configuration or driver. Full-SoC area, timing and
array-peak figures for the same builds are in
[`api_fpga.md`](api_fpga.md#8-reference-resource--throughput).

---

## 6. How to reproduce

```sh
source env.sh
python3 test/model_matrix/run_matrix.py --throughput            # JSON lines
python3 test/model_matrix/run_matrix.py --throughput | column -t  # readable
```

To estimate a different array, call the Python API:

```python
from test.model_matrix import get_matrix_catalog, estimate_throughput

model = get_matrix_catalog()["resnet18"]
est = estimate_throughput(model)                                   # 16×16 @ 133 MHz default
est = estimate_throughput(model, simd_k=8, lanes_n=8, clock_hz=100e6)  # previous reference
print(est.estimated_fps, est.bottleneck)
```

The catalog stores the canonical MAC count, weight size, layer count and efficiency assumption;
adjust those fields (with a cited source) if you want to model a different checkpoint or input
resolution. Keep the assumptions visible: the goal is comparability, not a single "true" FPS.
