# `litenpu.bench` — Cross-Platform Benchmark Framework & Real Model/Dataset Suite

`litenpu.bench` is the **100% board-agnostic** performance profiling, bottleneck analysis, and quantized model accuracy evaluation framework for **LiteNPU** (coupled to hardware exclusively via `--hw-dir` / `--bundle` / `csr.csv` / `hw_manifest.json` — zero `targets/` imports).

> **Phase 6 working-tree status (implementation, tests, and docs complete and independently verified PASS in the uncommitted working tree atop Phase 5 commit `0e4b5da` — `V-STATIC-P6` `build/refactor/verify/P6/static/report.md`, `V-SIM-P6` `build/refactor/verify/P6/sim/report.md`; ready for the Phase 6 commit — commit hash not claimed):** all benchmark/compiler tooling consumes v6-only packages emitted by the current compiler (`compile_onnx_to_package`) and executes them with the clean-room v6 `GoldenTileEmulator` via the retained `emulator` backend. Phase 5 runtime/context/scheduler/executor implementation remains in tree and was independently verified PASS at Phase 5 exit (`V-STATIC-P5` `build/refactor/verify/P5/static/report.md`, `V-SIM-P5` `build/refactor/verify/P5/sim/report.md`; committed at `0e4b5da`). Phase 6 working-tree changes relevant to benchmarking/profiling: `test/profiling/adapter_analysis.py` updated to the Phase 6 thin-adapter boundary model (ORT/ET execute via public `litenpu_context_*` with shared model + pooled/TLS contexts; framework wrappers still use LOGICAL host views so the structural copy-pass model is unchanged; `direct_io_eligibility.adapter_path_zero_copy_bo_possible` is `True` for direct C/ET tensor-view APIs forwarding caller BO/RAW views, qualified that framework wrappers cannot pass BO/RAW directly; source-pattern audit 27 patterns / 6 files all positive); generated 64B `HWTileDesc` contract single source (`spec/plan_contract.json` + `tools/gen_contracts.py` -> `compiler/_hw_desc_contract_gen.py` / `driver/include/internal/litenpu_hw_desc_contract_gen.h`, `--check` OK); single emitter (`compiler/plan_emitter.py`) with `litenpu_emit_*` removed and `litenpu_cmd_builder.c` shrunk to a 132-line graph container (30 `driver/common/*.c` modules); new lint rules (`descriptor_emitter_reintroduction`, `descriptor_bitfield_mirror`, `kernel_handwritten_op_branch`) with baseline unchanged at 27 entries and independent `check_layers` `PASS: findings=103 baselined=103 non_baselined=0`. Runtime metrics/fixes independently verified PASS by `V-STATIC-P6` (`build/refactor/verify/P6/static/report.md`, zero blocking defects) and `V-SIM-P6` (`build/refactor/verify/P6/sim/report.md`: 48 suite-runs across 47 distinct modules, 350 test-runs / 344 distinct tests, 0 failures/errors/skips): eligible 1-in/1-out RAW INT8 caller-BO direct-IO copy passes/bytes 2→0 / 0 B via runner stats instrumentation while framework LOGICAL wrappers remain 4 total boundary passes (2 staging + 2 runner workspace copies, not claimed 0), staged strided/FP32 per-direction transform ≤1, warm sync/async/batch and per-item batch allocation 0 with disclosed one-time cold staging 256 B / lazy >16 context growth 544/768 B / one-time async slot tracking 7616 B (no "zero on every first call" claim), ET/ORT >16 IO 0 per-execute adapter heap allocation, shared FP32 quant/dequant scalar primitives, CPU-fallback packed-weight mapping fix, HW `IM2COL_NEEDED` prepass + grouped scratch contract, and golden manifest only `oracle.source_sha256` explicit refreeze (`44a003d4…`) after intentional `compiler/emulator.py` grouped support (frozen `.bin` unchanged; fresh `test_golden_corpus`/`test_oracle_independence` PASS); strict host/RV32 30/30 compiles, prod/mock/kernel builds and `gen_contracts --check` PASS; no RTL/kernel/UAPI/public API changes. Non-blocking notes: pre-existing RV32 div helpers in unchanged `litenpu_layout.o`/`litenpu_session_io.o` are not introduced by Phase 6; kernel table-driven validator migration/exemption remains Phase 7; 3 new suites carry conditional host-compiler skip guards (0 executed skips); unrelated `.gitignore` + an unrelated untracked coupling-plan note are excluded from the Phase 6 commit. The tree has **90 root `test/test_*.py` files** including the 11 new Phase 6 suites (`test_adapter_io_limits.py`, `test_cpu_fallback_packed_weights.py`, `test_descriptor_contract_gen.py`, `test_grouped_im2col_plan_parity.py`, `test_hw_im2col_prepass.py`, `test_partitioner_capability_rules.py`, `test_phase6_lint_rules.py`, `test_phase6_three_way_consistency.py`, `test_quant_layout_parity.py`, `test_runtime_alloc_reuse.py`, `test_runtime_direct_io_zero_copy.py`) alongside the Phase 5/earlier suites. Production execution goes through the Phase 5 runtime/context/executor paths with `-9 LITENPU_ERR_UNSUPPORTED_OP` limited to genuine capability/contract gates. Deployment bundles contain production artifacts (bitstream, optional BIOS/boot ROM, `csr.csv`, models, optional `payload.bin`, `bundle_manifest.json`); the production PCIe boot ROM source remains under `software/pcie_boot_rom/`. Clean-build bitstreams and `.pkg.bin` packages must come from the current tree (no pre-3B compatibility); v4/v5/unknown packages cleanly reject with `LITENPU_ERR_BAD_ABI`. Device URIs are canonical (`npu://`, `baremetal://`; test-only opt-in `mock://`). `bench/run_hw_test.py` remains bundle preflight/validation and optional `--load`, with board verification only in Phase 8 `V-HW-FINAL`; Phase 7 kernel/backend/bare-metal and Phase H1-H3 remain planned later work.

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
