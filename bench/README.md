# `litenpu.bench` — Cross-Platform Benchmark Framework & Real Model/Dataset Suite

`litenpu.bench` is the **100% board-agnostic** performance profiling, bottleneck analysis, and quantized model accuracy evaluation framework for **LiteNPU** (coupled to hardware exclusively via `--hw-dir` / `--bundle` / `csr.csv` / `hw_manifest.json` — zero `targets/` imports).

> **Project status:** Phases P1–P9 are committed (P1 `4dcd0dc` … P9 `c5d2920`); Phase 10 cleanup (P10.S1) and documentation closeout (P10.S2) are complete and staged for the final Phase 10 commit of this refactor series; final phase-exit verification and the Phase 10 commit remain integrator-owned (see git history and phase reports; no P10 commit hash is claimed here). Current tree counts: 193 root `test/test_*.py`, 42 `driver/common/*.c`, raw `stride|STRIDED|PAD64` grep 25/42 informational, profiling source-pattern audit 27 patterns across 9 files, 11 generated artifacts (`GENERATED_RELS=11`, including `adapters/onnxruntime/_ep_context_gen.py` and adapter-local `adapters/onnxruntime/_ep_context_gen.h`), 22 baseline entries, `check_layers.py` `PASS: findings=98 baselined=98 non_baselined=0`. Benchmark/profiling tools remain v6-only and board-agnostic (static structural mirrors plus deterministic host/mock runtime evidence; board timing is not claimed). See [`../docs/software_stack_cleanup_audit.md`](../docs/software_stack_cleanup_audit.md) for the cleanup audit and [`../docs/README.md`](../docs/README.md) for the documentation index.


---

## 1. Modular Subpackage Layout

```text
bench/
├── README.md                   # Architecture & CLI reference (this file)
├── run_hw_test.py              # [File 3] Deployment bundle preflight, GoldenTileEmulator checks & cycle/GOPS report
├── analyze_bottlenecks.py      # Level 1–3 model benchmark and offline roofline/bottleneck CLI
├── workloads.py                # Parametric synthetic `.pkg.bin` microbenchmark builders
├── onnx_llm/                   # Generalized real-LLM benchmark over `software/llm/serve_llm.py`
│   ├── bench.py                # Managed server, prefill/decode/opentpu/stream/concurrency suites, JSON/MD reports
│   ├── cli.py                  # Standalone CLI (`python3 bench/onnx_llm/cli.py`)
│   └── README.md               # Usage & metric definitions
├── llamacpp_llm/               # Pure-stdlib `llama.cpp` benchmark suite aligned with `software/llamacpp/`
│   ├── bench.py                # `llama-bench`, 512p+64 HTTP/SSE reference, M>1 concurrency & live NPU telemetry
│   ├── cli.py                  # Standalone CLI (`python3 bench/llamacpp_llm/cli.py`, supports `--dry-run`)
│   └── README.md               # Usage, suites & output schema
├── bench_llamacpp_moe.py       # Synthetic `GGML_OP_MUL_MAT_ID` & GGUF MoE ablation driver (Stage 6 WP6C)
├── fixtures/
│   └── mnist/                  # [U0] Shared MNIST fixture/CLI package (`dataset.py`, `train_export.py`)
├── profiler/                   # Generic cycle-share decomposition, analytical Roofline & XADC helpers
│   ├── log_parser.py           # Generic cycle-share decomposition helper (`decompose_job_cycle_shares`, dual-clock `sys`/`npu` split)
│   └── roofline.py             # Analytical `TileEngine` + `CommandRing` cycle model (`npu_clk_freq`) & K-sweep regression
├── bottlenecks/                # Preset microbenchmark suite exports & static workload profile helpers
│   └── suites.py               # Static analytical workload profile & preset suite re-exports
├── models/                     # Multi-Level Real Model & Real Dataset Zoo (cached in `build/bench_cache`)
│   ├── datasets.py             # Offline-resilient MNIST 28x28, Natural-Scene RGB 16x16x3 & Token-Motif datasets
│   ├── trainers.py             # Pure-NumPy trainers, percentile QDQ calibrators, W4A8/MatMulNBits exporters
│   └── zoo.py                  # 10 trained/calibrated models across Level 1, Level 2, and Level 3
└── runners/                    # Unified `emulator` backend runner & JSON/MD reporter
    ├── runner.py               # `run_benchmark_suite` (`0-ULP` parity + Task Accuracy + Roofline GOPS)
    ├── reporter.py             # Structured JSON + GitHub-Flavored Markdown table generator
    └── cli.py                  # Standalone CLI (`python3 bench/runners/cli.py`)
```

---

## 2. Multi-Level Real Model & Dataset Zoo (`bench/models/`)

All models and datasets are deterministically trained/calibrated in pure NumPy/ONNX (zero `torch` or network requirement; uses local IDX MNIST files automatically if `--mnist-dir` is provided) and cached under `build/bench_cache/`:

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

### Emulator Accuracy & Performance Suite (No FPGA Required)

```sh
python3 bench/runners/cli.py \
  --backends emulator \
  --levels 1,2,3 \
  --num-samples 24 \
  --output-dir build/bench_report
```

Pass `--hw-dir build/hw/my_board` to evaluate against a board build's exact tile geometry and `HWFeature` mask instead of the default `--features FULL` config. The CLI reports 0-ULP parity, task accuracy, and analytical roofline telemetry in JSON and Markdown.

### Deployment Bundle Preflight & Hardware Telemetry

Use a production bundle from `deploy/bundle.py` (`fpga.bit`, optional `bios.bin` / `pcie_boot_rom.bin`, `csr.csv`, models, optional `payload.bin`, `bundle_manifest.json`). `--cable` optionally overrides the `openFPGALoader` programmer (default: `jtag_cable` from the bundle manifest / `hw_manifest.json` / `csr.csv`); add `--load` to program the bundle bitstream into volatile SRAM. Omit `--load` if you have already programmed the FPGA.

```sh
python3 bench/run_hw_test.py \
  --bundle build/bundles/my_board \
  --uri npu:// \
  --out-json build/bench/my_board_report.json
```

`run_hw_test.py` validates `bundle_manifest.json` artifacts, checks hardware capability metadata, reconstructs expected outputs with `GoldenTileEmulator`, and records preflight/cycle/GOPS metadata. Use canonical `npu://` or `baremetal://` (`mock://` is test-only and requires `--allow-mock`). Without `--bundle`, the tool can assemble a benchmark bundle from `--hw-dir` / `--csr-csv` (or `--onnx`), and `--bundle-only` stops after bundle assembly and preflight.

### Real-LLM Throughput Benchmark (`bench/onnx_llm`)

```sh
python3 bench/onnx_llm/cli.py \
  --bundle-dir build/llm_models/qwen35_0.8b_hf_bundle \
  --hw-dir build/demo_pcie_mig_xcku5p_16_2_FULL_220M \
  --uri npu://0 \
  --out-dir build/llm_benchmark
```

Runs prefill, decode, openTPU-style 512p/64t reference, stream TTFT, and concurrency suites against the production OpenAI-compatible LLM server (managed ephemeral server per `--bundle-dir`, or attach to an existing `--endpoint`).

### `llama.cpp` GGUF Benchmark Suite (`bench/llamacpp_llm` & `bench/bench_llamacpp_moe.py`)

```sh
# Dry-run plan preview (pure stdlib; auto-detects Dense vs MoE GGUF metadata without touching FPGA hardware)
python3 bench/llamacpp_llm/cli.py \
  --model build/models/qwen3-0.6b-q4_k_m.gguf \
  --uri npu://0 \
  --dry-run

# Full sweep (llama_bench + 512p+64 reference + M>1 concurrency) with MoE ablation
python3 bench/llamacpp_llm/cli.py \
  --models-dir build/models \
  --uri npu://0 \
  --suites all \
  --moe-mode ablation \
  --include-cpu-baseline \
  --out-dir build/llamacpp_benchmark
```

`bench/llamacpp_llm/` is a pure-stdlib suite aligned with `software/llamacpp/` covering native `llama-bench -nkvo 1 -o json` (with live NPU monitor telemetry and `LITENPU_MOE_STATS=1`), managed `serve.py` 512p+64 HTTP/SSE reference, and multi-user concurrency (`1,2,4,8`). For standalone C++ `GGML_OP_MUL_MAT_ID` microbenchmarking, see `bench/bench_llamacpp_moe.py`.

### Model Suite & Offline Roofline Analysis

```sh
python3 bench/analyze_bottlenecks.py \
  --suite models \
  --backends emulator \
  --levels 1,2,3 \
  --work-dir build/perf_analysis

python3 bench/analyze_bottlenecks.py \
  --suite roofline \
  --features FULL \
  --work-dir build/perf_analysis
```

`--suite models` runs the Level 1–3 accuracy/performance suite (`emulator` only). `--suite roofline` produces offline static workload profiles and analytical TileEngine roofline ceilings without board hardware.
