# `litenpu.bench` — Cross-Platform Benchmark Framework & Real Model/Dataset Suite

`litenpu.bench` is the **100% board-agnostic** performance profiling, bottleneck analysis, and quantized model accuracy evaluation framework for **LiteNPU** (coupled to hardware exclusively via `--hw-dir` / `--bundle` / `csr.csv` / `hw_manifest.json` — zero `targets/` imports).

> **Phase 7 working-tree status (independently verified PASS — `V-STATIC-P7` `build/refactor/verify/P7/static/report.md` and split reports under `build/refactor/verify/P7/static/`; `V-SIM-P7` `build/refactor/verify/P7/sim/report.md` and split reports under `build/refactor/verify/P7/sim/`: 169 fresh test-runs, 0 failures/errors/executed skips, 4 reused-with-hash suites in `.contract`; host-only verification — no board/hardware test performed, ORCH post-P7 hardware test pending/separate, board timing remains Phase 8 `V-HW-FINAL`; no Phase 7 commit hash claimed):** Phase 0/1/2/3A/3B are committed (`899b0ec`/`126679b`/`1b68961`/`1cbdef5`/`3696a2a`); Phase 5 is committed at `0e4b5da` and independently verified PASS (`V-STATIC-P5` `build/refactor/verify/P5/static/report.md`, `V-SIM-P5` `build/refactor/verify/P5/sim/report.md`); Phase 6 was independently verified PASS at its exit (`V-STATIC-P6` `build/refactor/verify/P6/static/report.md`, `V-SIM-P6` `build/refactor/verify/P6/sim/report.md`: 48 suite-runs/47 distinct modules, 350 test-runs/344 distinct tests, 0 failures/errors/skips; no Phase 6 commit hash claimed). Phase 7 implementation in the uncommitted working tree adds: generator structural invariants and dynamic capability features from `spec/plan_contract.json` with `align_semantics: metadata_only` (hardcoded `_HWD_FEATURE_NAMES` removed; generated Python/C artifacts refreshed; templates/golden unchanged); loader Option A production context (`lp_plan_validate_v6_package_ctx()`/`lp_pkg_load_and_validate_ctx()`) evaluating every template with generated full-config rules and deterministic error mapping while structural-only validation is available by clearing `LP_PLAN_VALIDATION_FLAG_CHECK_DESC_CONFIG`; compiler emitter final `evaluate_descriptor(check_config=True)` self-check (`EMITTED_DESCRIPTOR_CONTRACT`, emitted bytes unchanged) and read-only boot-ROM contract-parity tests; kernel table-driven generated full-config validator with the legacy lint exemption removed (`_KERNEL_LEGACY_OP_BRANCH_EXEMPTIONS` empty; 107-case/307-row Python/C/kernel/mock parity matrix, 301 mock rows + 6 documented uint8-caps overflow skips); kernel UAPI ABI v3 + graph-create v2 structural relocs and address-free TILE/OP_SET_BASE/OP_NOP_FENCE binding (v1 remains TILE-only/zero-reloc reject), `NPU_BATCH_SPREAD` removed/reserved-rejected (`-EOPNOTSUPP`; unknown `-EINVAL`), `GROUP_WAIT` mapped to `NPU_BATCH_GROUP_FENCE`, kernel graph handle cache/lifecycle (warm create once, destroy/stale invalidation, 0 leaks); MF-22 kernel inline fence/allocation reduction + exact/coalesced range `BO_SYNC` + `wait_seq`/IRQ/10 ms wait slice preserved and bounded W=4 runtime kernel batch group submission (one `submit_batch_ext`/one group wait per chunk, in-place workspace root grow keeps 3 root BOs, warm heap/BO alloc 0, 5-item 4+1 chunks, bounded staged cold allocations 3 calls/1280 B, serial W=1 fallback without `submit_batch_ext`); MF-23 backend batch scratch reuse (warm alloc 0), hash BO lookup (2048 BOs ~1.16–1.21 probes/lookup), zero-size `BO_SYNC` skip, per-BO lifecycle unchanged at 3 ioctls + 1 mmap (`BO_MAP` retained for UAPI-safe mmap offset, disclosed), runtime/session metrics/rollback; MF-24 baremetal range-aware cache with full-flush fallback (reference LiteX VexRiscv exposes no range D-cache APIs) and optional L2 range/`flush_l2_cache`; MF-25 demo/baremetal 64B stride/BO, range sync, L2 policy, POST gate and multi-IO fixes. Measured host/mock §5.7 targets: pure 1-seg 3 sync runs 13 ioctl-class (1 graph create+3 submit+3 wait+6 sync; baseline 15), hybrid 3-seg 3 runs 39 (3+9+9+18; baseline 45), 3-item batch cold core 9 / warm 8; real-backend cold total 19 includes disclosed one-time workspace-slice grow (+10: 3 `BO_CREATE`+3 `BO_MAP`+3 `BO_DESTROY`+1 `QUERY_DEVICE`, 3 mmap; warm <=9) and one-time backend heap allocations (`backend_heap_alloc=6`: 5 `graph_create` temp arrays + 1 batch scratch; warm 0); model BOs 3 shared across contexts (delta 0), workspace 3 roots/context, 0 leaks, explicit range `BO_SYNC` (0 full-BO/zero-size sentinel); board timing remains Phase 8 `V-HW-FINAL`. The tree has **116 root `test/test_*.py` files** (13 Phase 7 suites, 11 later performance/hardening suites, and 2 Phase 2 validator/loader suites listed in `test/README.md`); `test/test_v4_mf01_runner_baking.py` has a minimal test-only correction for direct-BO binding-setup `OP_SET_BASE` mock cycles (0-ULP/stats assertions unchanged; fresh PASS in `V-SIM-P7` runtime-cache, superseding the earlier W6 log). Split-verification evidence registry: `build/refactor/P7/EVIDENCE_REGISTRY.md`. Per user directive, `doc/` was left untouched and excluded from this docs pass. Host-only verification performed no board/hardware test (ORCH post-P7 hardware test pending/separate). Benchmark/profiling impact: all tools still consume v6-only packages and the clean-room emulator backend; profiling models remain static structural mirrors (Phase 7 runtime metrics are deterministic host/mock assertions from the evidence registry, not board/cycle timing).

Ownership guards for the C runtime (`tools/check_layers.py` `OWNERSHIP_RULES` including P5.S3 `session_shell_ownership`, P5.S4 `single_error_diag_owner_failures`, P6.S1 runner-split include-direction/declaration-only header/kernel-prefix rules, P6.S2 runtime caller-allocated accessor/field-ownership rules, P6.S3 runtime probe guard `runtime_probe_direct_field_access`, and P6.S4 representative call-chain/wrapper audit `ownership_forwarding_only_wrapper_findings()` + `tools/ownership_metrics.py --stage P5.S2`/`P5.S3`/`P5.S4`/`P5`/`P6.S1`/`P6.S2`/`P6.S3`/`P6.S4`/`P6` + `test/test_ownership_rules.py`) are host-only static gates and do not alter benchmark APIs or model evaluation paths. P6.S1 covers the `runner` owner group (`litenpu_runner.c`, `litenpu_runner_io.c`, `litenpu_runner_templates.c`, `litenpu_runner_kg.c`, `litenpu_runner_async.c`, `litenpu_runner_rows.c`), declaration-only `litenpu_runner_internal.h` (runner modules plus existing core callers `litenpu_exec_{core,io,async}.c`) and owner-only declaration-only type-layout `litenpu_runner_private.h` (explicit `allowed_headers` edge to `internal.h`; no function bodies/static inline/mutable globals), puts all runner `.c`/`.h` plus prefix `litenpu_runner_` in kernel forbidden basename/prefix sets, and uses `--stage P6.S1` activation (runner private fields remain informational `pending_legacy` until `--stage P6.S2`); `--stage P6.S2` keeps the same active keys/thresholds while activating the runtime/runner/executor/liveness/layout/plan_cache/bo/backend/cmd_builder/cpu_fallback/diag_* owner-group field rules (scheduler-owned fields remain pending until P7.S2) and reporting informational `metrics.runtime_caller_allocated_contract_failures` for complete caller-allocated runtime types + narrow accessors in shared `litenpu_runtime.h`/`litenpu_runtime.c`; `--stage P6.S3` completes the test/profiling runtime probe migration (full-type stack/static allocation and `wcfg.sync_state` allowed; direct runtime field accesses in embedded C harness strings fail `runtime_probe_direct_field_access`) and activates `runtime_probe_direct_field_accesses=0` with runtime/workspace `pending_legacy=[]`; P6.S4 completes the forwarding-wrapper/call-chain convergence (`--stage P6.S4`/`--stage P6`): the 9-key P6 metric set includes representative call-chain completeness (`max_public_to_leaf_hops<=3`, `direct_bypass_calls=0`, all 12 representative `call_chains[].complete=true`, no representative `unresolved_calls`; selected-chain unresolved symbols fail `call_chain_incomplete:<entry>` while auxiliary unknown symbols remain informational) and `ownership_forwarding_only_wrapper_findings()` rejects unallowlisted forwarding-only wrappers on representative chains; the P6.S2 single runner scratch-layout helper, dedicated `batch_state` substructure, and explicit static-profile capacity changes preserve benchmark APIs/measurement methodology (warm allocation behavior unchanged; eligible host-runner create uses separate `kg_cache`/`batch_state` allocations whose total requested bytes stay within the documented pool budget). Current counts: 37 `driver/common/*.c` modules; literal stride/STRIDED/PAD64 grep 24/37 informational; profiling source-pattern audit 27 patterns across 9 files; `tools/architecture_baseline.json` 25 entries and `check_layers.py` PASS findings=101 baselined=101 non_baselined=0; 116 root `test/test_*.py` files.

---

## 1. Modular Subpackage Layout

```text
bench/
├── README.md                   # Architecture & CLI reference (this file)
├── run_hw_test.py              # [File 3] Deployment bundle preflight, GoldenTileEmulator checks & cycle/GOPS report
├── analyze_bottlenecks.py      # Level 1–3 model benchmark and offline roofline/bottleneck CLI
├── workloads.py                # Parametric synthetic `.pkg.bin` microbenchmark builders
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
