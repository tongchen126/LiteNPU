# `litenpu.bench` — Cross-Platform Benchmark Framework & Real Model/Dataset Suite

`litenpu.bench` is the **100% board-agnostic** performance profiling, bottleneck analysis, and quantized model accuracy evaluation framework for **LiteNPU** (coupled to hardware exclusively via `--hw-dir` / `--bundle` / `csr.csv` / `hw_manifest.json` — zero `targets/` imports).

> **Phase 5 status (implementation complete and independently verified PASS — `V-STATIC-P5` `build/refactor/verify/P5/static/report.md`, `V-SIM-P5` `build/refactor/verify/P5/sim/report.md`; ready for the Phase 5 commit — commit hash not claimed in docs; static-verification fixes from initial B-01..B-11/M-01..M-03 through post-rerun delta/final layout LOC splits/consolidation, doc/metric truthfulness, and latest compiler mixed-ONCHIP/DDR slot fallback + demo ONCHIP binding fixes applied in the working tree):** all benchmark/compiler tooling consumes v6-only packages emitted by the current compiler (`compile_onnx_to_package`) and executes them with the clean-room v6 `GoldenTileEmulator` via the retained `emulator` backend (historical Phase 4 verification reports remain under `build/refactor/verify/P4/` for the Phase 4 tree). Phase 5 runtime/context/scheduler/executor implementation and the static-verification fix set are present in the working tree (serial ExecutionPlan executor, public `litenpu_context_*` API and public load diagnostics, model-owned shared BOs and workspace admission/isolation, public load diagnostics (`litenpu_load_diag_t`), safe BO pin lifecycle/destroy lifetime, scheduler deferred priority/aging/cancel/timeout/watchdog/core-reset/cap/fence-outcome behavior, per-core ONCHIP affinity/reservation/binding/reclaim + BO metadata generation/binding `onchip_generation` reset isolation, exact `DMA_COHERENT_IO` external-output publish-sync skip semantics, explicit pool/config/registry interfaces (`litenpu_pool.c`, `litenpu_runtime_config.h`), FALLBACK_CLASSIFY layout-only fallback separation, MF-16 exact range sync with order/liveness-aware boundary sync, MF-17 fused staging, MF-26 C packer parity, MF-14 capability matrix and MF-15 direct-IO/liveness, mechanical runner/CPU frozen-descriptor layout resolution with approved pure `lp_layout_*` modules `litenpu_layout.c`/`litenpu_layout_f32.c`/`litenpu_layout_runtime.c` + `litenpu_layout_view.c` helper and `litenpu_session_io.c` boundary, legacy `litenpu_cmd_builder*.c` excluded until Phase 6 removal, §5.7 raw grep 22/31 modules informational only, 31 common C modules all <=2500 lines), with M5 test migration complete and local implementation/fix logs under `build/refactor/P5/`. Latest compiler mixed-ONCHIP/DDR slot policy (ONCHIP allocations emitted only when slot 4 can be exclusively ONCHIP, otherwise deterministic all-DDR fallback with `total_onchip_bytes=0` preserving pure all-ONCHIP plans; `layout_normalize` rejects mixed/multiple ONCHIP slots; runtime B-06 single-slot-space invariant) and demo `mlp_gemm_chain` space-7 ONCHIP BO binding/error checks are applied. Phase 5 is independently verified PASS (`V-STATIC-P5` `build/refactor/verify/P5/static/report.md`, `V-SIM-P5` `build/refactor/verify/P5/sim/report.md`); ready for the Phase 5 commit — commit hash not claimed in docs. The tree currently has **79 root `test/test_*.py` files** including the Phase 5 suites (`test_context_concurrency.py`, `test_runtime_scheduler.py`, `test_model_residency.py`, `test_bo_pin_lifecycle.py`, `test_weight_pack_parity.py`, `test_layout_rows_copy.py`, `test_layout_runtime_residuals.py`, `test_mixed_onchip_slot_fallback.py`, `test_runtime_capabilities.py`, `test_runtime_direct_io.py`, `test_runtime_pool_config.py`, `test_onchip_reservation.py`, `test_runner_destroy_dma_coherent.py`, `test_kernel_profile_consistency.py`, `test_runner_row_resolution.py`, `test_executor_boundary_sync.py`, extended `test_plan_executor_serial.py`). Production execution now goes through the Phase 5 runtime/session/context/executor paths; `-9 LITENPU_ERR_UNSUPPORTED_OP` remains only for genuinely unsupported capability/contract gates (for example active `tile_loop.pipe_depth > 0`, `LITENPU_BATCH_FLAG_SPREAD`, and unsupported op/dtype/layout combinations). Deployment bundles contain production artifacts (bitstream, optional BIOS/boot ROM, `csr.csv`, models, optional `payload.bin`, `bundle_manifest.json`); the production PCIe boot ROM source remains under `software/pcie_boot_rom/`. Clean-build bitstreams and `.pkg.bin` packages must come from the current tree (no pre-3B compatibility); v4/v5/unknown packages cleanly reject with `LITENPU_ERR_BAD_ABI`. Device URIs are canonical (`npu://`, `baremetal://`; test-only opt-in `mock://`). `bench/run_hw_test.py` remains bundle preflight/validation and optional `--load`, with board verification only in Phase 8 `V-HW-FINAL`.

---

## 1. Modular Subpackage Layout

```text
bench/
├── README.md                   # Architecture & CLI reference (this file)
├── run_hw_test.py              # [File 3] Deployment bundle preflight, GoldenTileEmulator checks & cycle/GOPS report
├── analyze_bottlenecks.py      # Level 1–3 model benchmark and offline roofline/bottleneck CLI
├── workloads.py                # Parametric synthetic `.pkg.bin` & ONNX microbenchmark builders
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
