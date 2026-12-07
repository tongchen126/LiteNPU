# `litexnn.bench` — Cross-Platform Benchmark Framework & Real Model/Dataset Suite

`litexnn.bench` is the **100% board-agnostic** performance profiling, bottleneck analysis, and quantized model accuracy evaluation framework for **LiteXNN** (coupled to hardware exclusively via `--hw-dir` / `--bundle` / `csr.csv` / `hw_manifest.json` — zero `targets/` imports).

---

## 1. Modular Subpackage Layout

```text
bench/
├── README.md                   # Architecture & CLI reference (this file)
├── run_hw_test.py              # [File 3] Standard FPGA bundle verifier & LXSL job telemetry runner
├── analyze_bottlenecks.py      # Multi-suite bottleneck, W4A8 scaling, CommandRing A/B & ablation CLI
├── workloads.py                # Parametric synthetic `.pkg.bin` & Phase 1–4 ONNX microbenchmark builders
├── profiler/                   # `[SCHED]` UART log parser, cycle decomposition, Roofline & XADC helpers
│   ├── log_parser.py           # `MODEL_INIT` / `DONE` / per-layer `[SCHED]` parser & dual-clock (`sys`/`npu`) split
│   └── roofline.py             # Analytical `TileEngine` + `CommandRing` cycle model (`npu_clk_freq`) & K-sweep regression
├── bottlenecks/                # Operator microbenchmarks, W4A8 scaling, CommandRing A/B & HWFeature ablation
│   └── suites.py               # Reusable cross-backend bottleneck & CommandRing ON-vs-OFF A/B helpers
├── models/                     # Multi-Level Real Model & Real Dataset Zoo (cached in `/tmp/opencode/litexnn/bench_cache`)
│   ├── datasets.py             # Offline-resilient MNIST 28x28, Natural-Scene RGB 16x16x3 & Token-Motif datasets
│   ├── trainers.py             # Pure-NumPy trainers, percentile QDQ calibrators, W4A8/MatMulNBits exporters
│   └── zoo.py                  # 10 trained/calibrated models across Level 1, Level 2, and Level 3
└── runners/                    # Unified cross-backend (`emulator`, `c_sw`, `fpga`) runner & JSON/MD reporter
    ├── runner.py               # `run_benchmark_suite` (`0-ULP` parity + Task Accuracy + Roofline GOPS)
    ├── reporter.py             # Structured JSON + GitHub-Flavored Markdown table generator
    └── cli.py                  # Standalone CLI (`python3 bench/runners/cli.py`)
```

---

## 2. Multi-Level Real Model & Dataset Zoo (`bench/models/`)

All models and datasets are deterministically trained/calibrated in pure NumPy/ONNX (zero `torch` or network requirement; uses local IDX MNIST files automatically if `--mnist-dir` or `LITEXNN_MNIST_DIR` is provided) and cached under `/tmp/opencode/litexnn/bench_cache/`:

| Level | Model ID | Family | Precision | Min `HWFeature` | Task & Metric |
| :---: | :--- | :--- | :---: | :---: | :--- |
| **L1** | `l1_mnist_mlp_int8` | MLP (`784->64->10`) | `INT8` | `CORE_BASE` | MNIST Top-1 + Cosine vs FP32 |
| **L1** | `l1_mnist_mlp_w4a8` | MLP (`784->64->10`) | `W4A8` (`g=32`) | `LOWBIT` | MNIST Top-1 + Cosine vs FP32 |
| **L1** | `l1_mnist_lenet_int8` | LeNet CNN | `INT8` | `CNN` | MNIST Top-1 + Cosine vs FP32 |
| **L1** | `l1_mnist_lenet_w4a8` | LeNet CNN | `W4A8` (`g=16`) | `CNN+LOWBIT` | MNIST Top-1 + Cosine vs FP32 |
| **L2** | `l2_resnet8_cifar_int8` | ResNet-8 (`16x16x3`) | `INT8` | `CNN` | 8-Class RGB Top-1 + Cosine vs FP32 |
| **L2** | `l2_mobilenetv2_int8` | MobileNetV2 (`IRB+DW3x3+ReLU6`) | `INT8` | `CNN` | 8-Class RGB Top-1 + Cosine vs FP32 |
| **L2** | `l2_sppf_unet_seg_int8` | SPPF + UNet Seg Head | `INT8` | `CNN` | Foreground Pixel IoU + Cosine vs FP32 |
| **L3** | `l3_tinyllm_int8` | Micro Transformer / TinyLLM | `INT8` | `SEQ_TF` | Sequence Motif Top-1 + `tok/s` |
| **L3** | `l3_tinyllm_w4a8_grp` | Micro Transformer (`MatMulNBits`) | `W4A8` (`g=16`) | `SEQ_TF+LOWBIT` | Sequence Motif Top-1 + `tok/s` |
| **L3** | `l3_vit_patch_int8` | ViT-Tiny Patch Classifier | `INT8` | `VIT` | 8-Class RGB Top-1 + Cosine vs FP32 |

---

## 3. Quickstart Commands

### Pure-Software Cross-Backend Evaluation (`emulator` + `c_sw`, No FPGA Required)
```sh
PATH="/root/conda_envs/litexR1/bin:$PATH" \
  /root/conda_envs/litexR1/bin/python3 bench/runners/cli.py \
  --backends emulator,c_sw \
  --levels 1,2,3 \
  --num-samples 24 \
  --compare-cmd-ring \
  --output-dir /tmp/opencode/litexnn/bench_sw_report
```

### Real-Silicon Evaluation on Any LiteXNN Board (`emulator` + `c_sw` + `fpga`, SRAM `--load`)
```sh
PATH="/root/conda_envs/litexR1/bin:$PATH" \
  /root/conda_envs/litexR1/bin/python3 bench/runners/cli.py \
  --backends emulator,c_sw,fpga \
  --levels 1,2,3 \
  --hw-dir /tmp/opencode/litexnn/hw_full \
  --port /dev/ttyUSB0 \
  --baud 115200 \
  --cable digilent_hs2 \
  --compare-cmd-ring \
  --load \
  --output-dir /tmp/opencode/litexnn/bench_fpga_report
```

### Multi-Bitstream Operator, `W4A8` Scaling & Roofline Bottleneck Analyzer
```sh
PATH="/root/conda_envs/litexR1/bin:$PATH" \
  /root/conda_envs/litexR1/bin/python3 bench/analyze_bottlenecks.py \
  --suite step10 \
  --hw-builds-dir /tmp/opencode/litexnn/hw_builds \
  --work-dir /tmp/opencode/litexnn/perf_analysis \
  --port /dev/ttyUSB0
```
