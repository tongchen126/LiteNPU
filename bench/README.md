# `litenpu.bench` — Cross-Platform Benchmark Framework & Real Model/Dataset Suite

`litenpu.bench` is the **100% board-agnostic** performance profiling, bottleneck analysis, and quantized model accuracy evaluation framework for **LiteNPU** (coupled to hardware exclusively via `--hw-dir` / `--bundle` / `csr.csv` / `hw_manifest.json` — zero `targets/` imports).

> **Phase 4 status (working tree; independently verified PASS `V-STATIC-P4`/`V-SIM-P4`; ready for the Phase 4 commit — no commit hash claimed):** all benchmark/compiler tooling consumes v6-only packages emitted by the current compiler (`compile_onnx_to_package`) and executes them with the clean-room v6 `GoldenTileEmulator` via the retained `emulator` backend. `V-STATIC-P4` PASS zero remaining defects (`build/refactor/verify/P4/static/report_r2.md`, original `report.md`; static gates `git diff --check`, `gen_contracts --check`, `check_layers` 138/138/0, strict C99/key py_compile, no RTL/target changes all PASS) and `V-SIM-P4` PASS (`build/refactor/verify/P4/sim/report_r2.md` and `report_r3.md`, original `report.md`; final emulator-flags delta fresh 19/19 tests 0 skips, manifest SHA matches emulator, frozen `.bin` unchanged; prior fresh reused per policy: core gate 238 pass + one documented opt-in `LITENPU_MATRIX_SIM` skip, R1/R2-SIM 3-tier 0-ULP 2 samples/24B, required-5/full-41 matrix 3-tier 0-ULP 41/41, C mock CommandRing 0-ULP, plan budget, build matrix; no board tests/no large `migen.sim`). Full 41/41 3-tier sweep passes, required-5/W4 proxies pass, 63 test files, one documented opt-in skip. Deployment bundles contain production artifacts (bitstream, optional BIOS/boot ROM, `csr.csv`, models, optional `payload.bin`, `bundle_manifest.json`); the production PCIe boot ROM source remains under `software/pcie_boot_rom/`. Clean-build bitstreams and `.pkg.bin` packages must come from the current tree (no pre-3B compatibility); v4/v5/unknown packages cleanly reject with `LITENPU_ERR_BAD_ABI`. Device URIs are canonical (`npu://`, `baremetal://`; test-only opt-in `mock://`). Production C runtime execution is Phase 5-deferred (execution APIs return `-9 UNSUPPORTED_OP`); `bench/run_hw_test.py` remains bundle preflight/validation and optional `--load`, with board verification only in Phase 8 `V-HW-FINAL`.

---

## 1. Modular Subpackage Layout

```text
bench/
├── README.md                   # Architecture & CLI reference (this file)
├── run_hw_test.py              # [File 3] Deployment bundle preflight, GoldenTileEmulator checks & cycle/GOPS report
├── analyze_bottlenecks.py      # Level 1–3 model benchmark and offline roofline/bottleneck CLI
├── workloads.py                # Parametric synthetic `.pkg.bin` & Phase 1–4 ONNX microbenchmark builders
├── profiler/                   # Generic cycle-share decomposition, analytical Roofline & XADC helpers
│   ├── log_parser.py           # Generic cycle-share decomposition helper (`decompose_job_cycle_shares`, dual-clock `sys`/`npu` split)
│   └── roofline.py             # Analytical `TileEngine` + `CommandRing` cycle model (`npu_clk_freq`) & K-sweep regression
├── bottlenecks/                # Operator microbenchmarks, W4A8 scaling, CommandRing A/B & HWFeature ablation
│   └── suites.py               # Reusable cross-backend bottleneck & CommandRing ON-vs-OFF A/B helpers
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
