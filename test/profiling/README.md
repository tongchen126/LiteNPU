# `test/profiling` — Fast Multi-Family LiteNPU Software-Stack Profiling Toolkit

Reusable toolkit for profiling every model family in `test/onnx_models/` across the
**Linux/framework software stack**, the **current bare-metal main stack**, and
**shared compiler/runtime code**. It uses only fast tiers:

- compile + IR / lowered `LayerDesc` structural profiling,
- host C99 SW-HAL (`c_sw`) runtime stats/per-layer profiles (host software-tier harness only),
- host-side ORT/ExecuTorch partitioner + shared session/runner boundary analysis,
- optional host `mock://` driver session probe (host wall timings only),
- **current bare-metal main** (`demo/baremetal/main.c` + shared `driver/common` +
  `backend_baremetal.c`) static audit, host mock static-profile runner/batch probe,
  and cached RV32 freestanding cross-compile/zero-heap audit.

**Out of scope:** LXSL legacy scheduler/firmware is excluded because the current bare-metal
main (`demo/baremetal/main.c`) does not use it.

**Deliberately excluded:** Python `migen.sim` sweeps/simulations (the toolkit never
invokes Migen simulation), large multi-sample RTL simulation, and FPGA/proprietary SDK
execution. All generated artifacts default under `build/profiling/`. No production
source files are modified; all toolkit code lives under `test/profiling/`.

---

## 1. Quick CLI Usage

Run from the repository root:

```sh
# List manifest models / families / categories
python3 test/profiling/profile_model.py --list-models
python3 test/profiling/profile_model.py --list-families
python3 test/profiling/profile_model.py --list-categories

# Profile one model (baseline: 16/16/16, simd_k=8, lanes_n=8, 128-bit DMA,
# features from model manifest)
python3 test/profiling/profile_model.py \
    --model resnet18 --config baseline \
    --output-dir build/profiling/resnet18

# Sensitivity geometry (16/32/32, simd_k=16, lanes_n=16, 256-bit DMA)
python3 test/profiling/profile_model.py \
    --model resnet18 --config sensitivity \
    --output-dir build/profiling/resnet18_sensitivity

# Explicit feature override plus optional host mock driver session probe
python3 test/profiling/profile_model.py \
    --model resnet18 --config baseline --features FULL \
    --driver-probe --verify \
    --output-dir build/profiling/resnet18_full

# Whole family/category batch
python3 test/profiling/profile_model.py \
    --family nlp --config baseline \
    --output-dir build/profiling/family_nlp

python3 test/profiling/profile_model.py \
    --category CNN --config baseline \
    --output-dir build/profiling/category_cnn

# Verified smoke set
python3 test/profiling/profile_model.py \
    --model resnet18,bert_base,vit_b16,resnet18_w4,dlinear_mlp \
    --config baseline --driver-probe --verify \
    --output-dir build/profiling/toolkit_smoke

# Lighter run: skip host mock bare-metal runner probe / cross audit
python3 test/profiling/profile_model.py --model resnet18 \
    --skip-baremetal-runner-probe --no-baremetal-cross-check \
    --output-dir build/profiling/quick
```

### Output layout

```
<output-dir>/
├── index.json / index.md
└── <model>/
    ├── <config>.json             # normalized litenpu.profiling.v1 profile
    ├── <config>.md               # human-readable tables + bare-metal section + hints
    └── <config>/                 # artifacts (unless --no-save-artifacts)
        ├── model.pkg.bin
        └── model_info.json
```

### Stage/option summary

| Flag | Default | Meaning |
|---|---|---|
| `--model`, `--models`, `--family`, `--category`, `--all` | required | Manifest filters (`test/onnx_models/manifest.json`) |
| `--config` | `baseline` | `baseline` (16/16/16, simd 8, lanes 8, DMA 128-bit) or `sensitivity` (16/32/32, simd 16, lanes 16, DMA 256-bit) |
| `--features` | model manifest mask | Explicit `HWFeature` expression (`FULL`, `CNN`, `CORE_BASE`, `0xB`, `POINTWISE+TRANSFORMER`, …) |
| `--onchip-arena-kb` | 0 | Optional on-chip scratchpad size in KiB |
| `--l2-size-kb` | 0 | Optional configured L2 cache size in KiB; gates `baremetal_main_litex_dual_cache_flush_cost` blocker/L2 zero-copy disable note (default 0 = no L2) |
| `--driver-probe` | off | Run optional host `mock://` driver session boundary probe (host wall timing only) |
| `--verify` / `--verify-ir` | off | Compare `c_sw` output 0-ULP against `GoldenTileEmulator` / GraphIR |
| `--skip-c-sw`, `--skip-adapter`, `--skip-adapter-partition` | off | Skip selected profilers |
| `--skip-baremetal` | off | Skip current bare-metal main static audit + host mock runner probe + cross audit |
| `--skip-baremetal-runner-probe` (alias `--skip-baremetal-sim`) | off | Skip host mock static-profile runner probe only |
| `--no-baremetal-cross-check` | off | Skip cached RV32 freestanding compile audit (default: enabled) |
| `--format` | `json,md` | Outputs to emit |
| `--no-save-artifacts` | save | Do not write `model.pkg.bin` / `model_info.json` |

---

## 2. Python API

```python
from pathlib import Path
from litenpu.compiler import GoldenTileEmulator
from test.profiling.catalog import (
    CONFIG_PRESETS, load_models, select_models, list_families,
    resolve_onnx_path, build_hw_config,
)
from test.profiling.structural import compile_entry, profile_structure
from test.profiling.c_sw import profile_c_sw, make_quantized_sample
from test.profiling.adapter_analysis import analyze_adapters, analyze_driver_static
from test.profiling.baremetal_runner_probe import run_baremetal_runner_probe
from test.profiling.baremetal_analysis import (
    baremetal_topology, baremetal_static_audit,
    baremetal_cross_compile_audit,
    analyze_baremetal,
)
from test.profiling.driver_probe import run_driver_probe
from test.profiling.pipeline import profile_one
from test.profiling.report import (
    write_json, render_model_markdown, render_index_markdown,
    compact_profile_summary,
)
from test.profiling.findings import (
    make_finding, validate_finding, emit_findings, load_findings,
    render_findings_markdown, SOFTWARE_LAYERS, SOFTWARE_LAYER_COMPONENTS,
    SOFTWARE_LAYER_LEAVES, PATH_RELEVANCE_VALUES,
    NECESSITY_VALUES, CRITICALITY_VALUES, STACK_VALUES,
)

# 1) Select model(s) and build a validated HardwareConfig
entry = select_models(models=["resnet18"])[0]
hw_cfg, cfg_desc = build_hw_config(entry, config="baseline")  # or features="FULL"

# 2) Compile + structural/runner plan
compiled, compile_s, onnx_path = compile_entry(entry, hw_cfg)
structure = profile_structure(compiled, hw_cfg, entry=entry,
                              compile_elapsed_s=compile_s, onnx_path=onnx_path)

# 3) Fast software tiers (c_sw is host software-tier harness only)
q_in, sample_meta = make_quantized_sample(compiled, distribution="uniform", seed=2026)
c_sw = profile_c_sw(compiled, hw_cfg, q_in=q_in, verify_emulator=True)
adapter = analyze_adapters(compiled, hw_cfg, model_entry=entry,
                           onnx_path=onnx_path, structure=structure)
driver_static = analyze_driver_static(compiled, hw_cfg, structure)

# 4) Current bare-metal main host mock runner probe + static/cross audit
expected = GoldenTileEmulator(compiled.pkg_bytes, hw_config=hw_cfg).run(q_in).reshape(-1)
bm_probe = run_baremetal_runner_probe(compiled, hw_cfg, q_in, expected)
bm = analyze_baremetal(compiled, hw_cfg, structure=structure, adapter=adapter,
                       host_runner_probe=bm_probe, run_cross_check=True)

# 5) One-shot full profile + artifacts + findings-ready metrics/hints
profile = profile_one(
    entry,
    config="baseline",
    artifact_dir=Path("build/profiling/my_run/resnet18/baseline"),
    run_driver_probe_enabled=True,
    verify_emulator=True,
)
write_json("build/profiling/my_run/resnet18/baseline.json", profile)
Path("build/profiling/my_run/resnet18/baseline.md").write_text(
    render_model_markdown(profile), encoding="utf-8"
)
```

`profile_one()` never raises on per-stage failures: compile errors, unavailable
partitioners, `c_sw`/mock-probe failures are captured in `errors` / `warnings` and
the relevant `*.available` / `*.error` fields.

---

## 3. Normalized JSON Schema (`litenpu.profiling.v1`)

Top-level keys:

| Key | Contents |
|---|---|
| `schema_version`, `generated_at`, `elapsed_total_s` | Metadata |
| `model` | Manifest metadata: `name`, `category`, `family`, `file`, `onnx_path`, `feature_requirement`, `feature_mask`, `reference`, `input_shape` |
| `config` | `preset`, `features`, `feature_mask`, `features_source`, tile/simd/lanes/DMA/on-chip geometry, `l2_size_kb`/`l2_size_bytes`/`l2_cache_configured`, `supported_dtypes` |
| `compile` | `status`, `elapsed_s`, `num_layers`, `hw_layers` (includes hybrid subset), `pure_hw_layers`, `hybrid_layers`, `cpu_fallback_layers`, `alias_layers`, `pure_hw_single_seg`, steps, submission estimate, logical/padded ops, package/arena/weights/epilogue bytes, required features/on-chip, weight-quant summary, fallback/hybrid reasons, boundary ops |
| `layers[]` | Per-layer op/dtype/shape/padding/flags/quant metadata, execution class, runner layer kind, arena offsets, logical/padded ops, fallback/hybrid reasons + `reason_provenance` (inferred from package fields/runner mirror), IR bindings |
| `ir_trace` | GraphIR vs lowered layer counts, op counts, inserted/fused layers, IO bindings |
| `phases` | Normalized phases: `load_verify`, `staging_copy`, `layout_transpose`, `quant_dequant`, `arena_bo`, `weight_pack_unpack`, `hw_dispatch`, `cpu_fallback`, `im2col_prepass`, `compact_rows`, `cache_sync`, `submit_wait`, `c_sw_runtime` (incl. `cycle_model`), optional `driver_probe` (incl. top-level `bo_alloc_summary`, `successful_runs`/`failed_runs`), `baremetal_main_static`, `baremetal_host_runner_probe` |
| `adapter_analysis` | ORT/ET `partitioners` (`disabled` / `auto_cpu`), `boundary_io` (LOGICAL layout transpose, FP32 quant/dequant, copy passes estimate), source-pattern audit |
| `driver_analysis` | Static runner plan, session boundary fast-path flags, direct-IO static eligibility |
| `baremetal_analysis` | `static_audit` (current main `demo/baremetal/main.c` static metrics, shared `driver/common` static pools/descriptor-buffer risk, `backend_baremetal.c` static metrics, freestanding lint, low-priority demo helpers, test inventory), `cross_compile_audit` (RV32 freestanding common/backend compile/nm), `host_runner_probe` (host `mock://` static-profile runner + batch BO 0-ULP results, host-only wall timings, `scheduler_pool_bytes` / `scheduler_pool_within_16k` scoped to device+BO+job slot pools only, `litenpu_model_load_buffer(copy_pkg_blob=false)` check), `model_baremetal` (static pool checks, `configured_l2_size_bytes`, `descriptor_buffer_aliasing_paths`), `path_comparison`, `blockers` (`linux_only` / `baremetal_only` / `shared` with `active_for_model`; L2 blocker active only when configured L2 > 0), scope notes |
| `findings_ready` | Flat metrics map + validated auto-generated `hints[]` + `attribution_guide` |
| `errors[]`, `warnings[]` | Captured stage failures/warnings |

### Measurement labels (important)

- **`c_sw` cycles** are deterministic **simulated cycles** from
  `software/src/litenpu_hal_sw.c`; they are not wall-clock time or real RTL/FPGA cycles.
  `c_sw` is only a **host software-tier harness** (not LXSL firmware profiling and not
  the current bare-metal main path). All `phase_cycles` buckets are marked
  `host_model_estimated: true` and `c_sw_runtime.cycle_model` records the model caveats:
  `stats.cpu_layers` is derived from the runner plan as actual CPU fallback and
  `stats.alias_layers` is separate (raw runtime count preserved as
  `cpu_layers_raw_runtime`); `stats.total_cycles` is normalized to
  `max(raw_coarse_total, accounted_phase_buckets, hw_cycles)` so it is always >=
  `hw_cycles`, with raw value preserved as `total_cycles_raw_coarse`; GEMM cycle model
  uses logical descriptor `eff_m` (`m_valid`), not padded `tile_m` (use structural
  `padded_ops`/`padded_ratio` for M-padding waste); and CPU fallback/prepass/compact/
  cache-sync small counters are charged by the coarse host read-cycle stub (~1 cycle per
  call), so those small phase counts are host-model estimates only, not performance
  percentages.
- **`timings_host_only_*` / `*_wall_ms_host_only` / `host_probe_*`** are host
  Python/subprocess wall-clock values only.
- **`driver_probe`** runs real `driver/common` + `backend_mock.c` on `mock://` with
  Linux/default host pools for the adapter/session boundary hypothesis; `runner_execution`
  includes C mock tile emulation, not silicon latency. `logical_fp32` keeps native dtype
  for non-quantizable integer IO (e.g. INT32 `input_ids`) and only uses FP32 views for
  INT8/UINT8 boundaries; synthetic input generation produces valid in-range INT32 index
  sequences from the package GATHER table range (`vocab_rows`) instead of arbitrary bytes.
  `available` requires top-level rc==0 **and** at least one successful run; failed runs
  carry per-run `rc`/`error` and `runs_derived`/`derived` are computed from successful runs
  only. If all runs fail, `available=false` and `error`/`run_error` are populated; pipeline
  retries `logical_q` when `logical_fp32` fails. Top-level `bo_alloc_summary` and
  `phases.driver_probe.bo_alloc_summary`/`bo_alloc_calls`/`bo_alloc_bytes` surface BO
  allocation totals previously only in `process_wraps`.
- **`baremetal_runner_probe`** compiles `driver/common` + `backend_mock.c` without
  `linux_platform.c`/`linux_file_io.c` and with `-DLITENPU_PROFILE_BAREMETAL=1`, so the
  shared driver/common static pools and `litenpu_runner_run` / `litenpu_runner_run_batch_bo`
  raw quantized flow match the current bare-metal main architecture (mock tile executor
  replaces `backend_baremetal.c`; MMIO/cache/IRQ costs are not included). It exercises
  the production default `enable_hw_baking=true`; shared `driver/common/litenpu_runner.c`
  keeps baked HW graph descriptors in `runner->desc_buf` and runtime/hybrid streaming
  scratch in a disjoint `runner->stream_desc_buf` on static bare-metal
  (`g_static_runner_descs` + per-runner `static_stream_descs`), caller-static-desc, and
  heap/Linux/host (`r->heap_descs` + `r->heap_stream_descs`) paths. The static audit
  reports `descriptor_buffer_aliasing_paths` and model risk separately in
  `baremetal_analysis` (false when the disjoint stream buffer is present).
- Raw `c_sw` covers runtime arena copies; adapter LOGICAL layout/FP32 boundary costs
  come from static IO analysis and optional host `driver_probe`.
- **Package ABI v5 input prepack contract (MF-02)**: unaligned spatial entry channels are no
  longer compiled as a graph CPU `entry_ch_align_pad` PAD layer. The compiler emits
  `PackageIOBinding` prepack metadata (`prepack_kind=CH_PAD_NHWC`, `prepack_pad_value`,
  logical `byte_size`, padded `row_stride_bytes`/storage bytes). Emulator, C runtime, runner and
  session prepack logical rows into padded internal rows (trailing channels zero-filled with the
  input zero-point byte) and fuse NCHW/NCL layout conversion and FP32 quantization where applicable.
  Profiles report `compile.input_prepack*`, `compile.input_storage_bytes`, per-binding prepack
  fields, and adapter `boundary_io.input_prepack` / fused copy-pass stages. Legacy ABI v4 packages
  (including old graph CPU PAD fallback) remain accepted and classified accordingly. Runner
  direct-in zero-copy for a prepack binding requires a prepacked caller BO of `storage_bytes`;
  logical raw frames are prepacked by the runner. `litenpu_runner_run_batch_bo` disables its
  zero-copy batch fastpath for all prepack bindings (even prepacked frames use staging), and the
  bare-metal bridge coherence gate likewise requires no input prepack.

---

## 4. Software-Stack Scope & Paths

### 4.1 Linux / framework stack

- **Compiler / package format (`compiler/lowering.py`, `lowering_passes.py`, `packer.py`)**:
  shared structural package + execution plan (PAD/IM2COL/CPU fallback/hybrid steps).
- **Kernel driver (`driver/kernel/`)**: Linux-only ioctl/submit/fence/BO/queue/IRQ wait
  path; never attributed to bare-metal.
- **Linux-specific library**: `driver/backends/backend_npu_dev.c`,
  `backend_linux_uio.c`, `backend_pcie.c`, `linux_platform.c`, `linux_file_io.c`.
- **Shared common library (`driver/common/`)**: `litenpu_bo.c`, `litenpu_session.c`,
  `litenpu_runner.c`, `litenpu_scheduler.c`, `litenpu_cmd_builder.c`,
  `litenpu_cpu_fallback.c`, `litenpu_weight_pack.c`, `litenpu_diag_core.c`; compiled into
  both Linux and bare-metal builds (with static pools when `LITENPU_PROFILE_BAREMETAL=1`).
- **Runtime adapters (`adapters/onnxruntime/`, `adapters/executorch/`)**: host-side
  partitioners + LOGICAL-view layout/FP32/staging copy estimates; optional real SDK
  execution requires `torch`/`executorch`/ORT plugin and is reported as unavailable when
  absent.

### 4.2 Current bare-metal main stack (primary bare-metal path)

- **Entrypoint (`demo/baremetal/main.c` + `Makefile` + `linker.ld`)**:
  - Phase 1: BIOS-style POST via `litenpu_demo_run_all` (0-ULP self-test + GOPS).
  - Phase 2: model load via `litenpu_runner_create` + 0-ULP golden self-test
    (`litenpu_runner_run` / `litenpu_runner_run_multi` for multi-IO).
  - Phase 3: external Wishbone batch bridge service loop (`CSR_NPU_BRIDGE_*`):
    1–2 buffer ping-pong BOs, doorbell IRQ/WFI (or spin) wait,
    `litenpu_runner_run_batch_bo`, WB checksum, cache syncs, completion spin.
  - DDR arena placement above `_ebss` / reserved payload (`DEMO_BM_FW_RESERVE_BYTES`,
    2 MiB image assert, high-DRAM arena offset for >=32 MiB boards).
- **Shared `driver/common` static profile (`LITENPU_PROFILE_BAREMETAL=1`)**:
  1 device, 64 BO / 32 job slots, 4 deferred queue / 0 deferred desc, 1 runner slot,
  2 static models/sessions, 1 delegate, 2 async slots, 256 layers / 32 IO max.
  Host mock probe exercises runner_create -> BO alloc -> raw `runner_run` -> raw
  `runner_run_batch_bo` + `litenpu_model_load_buffer(copy_pkg_blob=false)` and verifies
  0-ULP output vs `GoldenTileEmulator`.
- **Backend (`driver/backends/backend_baremetal.c`)**: 1..8-core CSR discovery, static
  coalescing arena allocator (256 KiB BSS fallback, 3 MiB high-DRAM path, 128 max blocks),
  CPU D-cache + optional L2 sync, WFI/IRQ/spin timeout wait, timer0/rdcycle timebase.
  No Linux kernel driver, no heap allocation in the shared stack.
- **RV32 freestanding cross audit**: cached `riscv64-unknown-elf-gcc` compile of
  `driver/common/*.c` + `backend_baremetal.c` with `-DLITENPU_PROFILE_BAREMETAL=1` and
  forbidden heap/libc symbol scan.
- **Low-priority demo helpers**: `demo/baremetal/fpga_img_batch_feeder.py`,
  `hw_wishbone_doorbell_demo.py` (static source metrics only; no Migen simulation is invoked).

### 4.3 Scope-labeled blockers

Each profile's `baremetal_analysis.blockers` lists:

- `linux_only`: kernel driver wait/IRQ/BO_SYNC path; ORT/ET LOGICAL layout + FP32
  quant/dequant + staging double copy; Linux session batch/async fast path dependence
  on `pure_hw_single_seg`; optional host framework SDK request.
- `baremetal_only` (current bare-metal main): backend static arena/alloc-block/pool
  bounds; LiteX dual CPU/L2 cache flush cost on sync boundaries (active only when
  configured `--l2-size-kb`/`l2_size_bytes > 0`; inactive at default `0`); Wishbone
  bridge/double-buffer service path; baked-graph vs hybrid/stream descriptor-buffer
  aliasing risk with hybrid layers (reported for static, caller-static-desc and heap/Linux
  paths); demo feeder/doorbell low priority.
- `shared`: compiler CPU/hybrid boundary layers (legacy/fallback channel PAD included);
  package ABI v5 input-prepack runtime boundary (active only when `input_prepack_required`);
  tile padding / W4A8 / quant metadata; zero-malloc freestanding static-pool constraints in
  shared driver/common.

---

## 5. Layer Attribution & Finding Schema (`litenpu.findings.v1`)

Use `test.profiling.findings` helpers so all family agents emit consistent findings.
Every finding contains `layer`, `component`, `layer_id`, `stack`, `path_relevance`,
`necessity`, `criticality`, `evidence`, `locations`, `metrics`, `recommendation`.

### Layers / components / path relevance

| `layer` | components | `path_relevance` default | Notes |
|---|---|---|---|
| `kernel_driver` | `driver/kernel` | `linux` | **Linux kernel driver only**; bare-metal has no kernel driver |
| `shared_common_library` | `driver/common`, `c_sw_host_runtime` | `shared`; `host_c_sw` for `c_sw_host_runtime` | Shared driver/common; `c_sw` host software-tier harness only |
| `linux_specific_library` | `driver/backends_linux`, `driver/platform_linux` | `linux` | Linux backends/block/file-IO |
| `baremetal_specific_code` | `driver/backends_baremetal`, `baremetal_main`, `baremetal_hal` | `baremetal_main` | Current bare-metal main (`demo/baremetal/main.c`), backend_baremetal.c |
| `runtime_adapter_code` | `onnxruntime`, `executorch` | `linux` | Framework host adapters |
| `demo` | free-form (low priority) | `shared` | Low-priority demo/feeder helpers |
| `compiler_rtl_adjacent` | free-form path | `shared` | Compiler/lowering/packer diagnostics + adjacent RTL |

`layer_id` leaf examples: `shared_common_library:driver/common`,
`baremetal_specific_code:baremetal_main`, `runtime_adapter_code:onnxruntime`.
`path_relevance` values: `linux`, `baremetal_main`, `legacy_lxsl` (reserved/out-of-scope),
`host_c_sw`, `shared`. The validator rejects `layer="kernel_driver"` with
`stack="baremetal"` or `path_relevance="baremetal_main"`.

- **Necessity** (`NECESSITY_VALUES`): `must_fix`, `should_fix`, `optional`
- **Criticality** (`CRITICALITY_VALUES`): `critical`, `high`, `medium`, `low`
- **Stack** (`STACK_VALUES`): `linux`, `baremetal`, `shared`, `unknown`

### Helper example

```python
from test.profiling.findings import make_finding, emit_findings

findings = [
    make_finding(
        title="Entry channel PAD forces CPU fallback on resnet18",
        layer="compiler_rtl_adjacent",
        stack="shared",
        path_relevance="shared",
        necessity="must_fix",
        criticality="high",
        summary="Entry PAD inserted by compiler is non-HW_ACCELERATED and splits HW segment.",
        evidence=["entry_ch_align_pad L0 execution=cpu", "pure_hw_single_seg=false"],
        locations=["compiler/lowering_passes.py", "compiler/lowering.py"],
        metrics={"cpu_fallback_layers": 1, "num_steps": 3},
        recommendation="Implement runtime input prepack / eliminate channel-pad CPU layer.",
        model="resnet18", family="classification", config="baseline",
        tags=["boundary", "padding"],
    ),
    make_finding(
        title="Shared descriptor buffer aliases baked graphs and hybrid streaming (static + heap/Linux)",
        layer="shared_common_library",
        component="driver/common",
        stack="baremetal",
        path_relevance="baremetal_main",
        necessity="must_fix",
        criticality="high",
        summary="Hybrid/stream emission reuses runner->desc_buf holding baked graph descriptors on both static bare-metal and heap/Linux paths.",
        evidence=["g_static_runner_descs used for baked graphs and hybrid streaming"],
        locations=["driver/common/litenpu_runner.c"],
        metrics={"enable_hw_baking_default": True},
        recommendation="Give static profile builds a separate stream descriptor buffer or disable baking for hybrid layers.",
        model="resnet18", family="classification", config="baseline",
        tags=["baremetal", "current-baremetal-main", "descriptor-buffer"],
    ),
]
emit_findings(
    findings,
    json_path="build/profiling/findings.json",
    markdown_path="build/profiling/findings.md",
)

# CLI validation/rendering of an existing findings JSON:
# python3 test/profiling/findings.py --input build/profiling/findings.json \
#     --output-dir build/profiling/findings_out
```

---

## 6. Guidance for Family Agents

For each model, inspect all relevant stacks and keep attribution explicit:

1. **Shared compile / IR boundary first** (`compile`, `layers`, `ir_trace`,
   `findings_ready.metrics.compile.*`):
   - record `pure_hw_single_seg`, `num_steps`, `hw_submission_estimate`,
     `cpu_fallback_layers`, `hybrid_layers`, `alias_layers`, `boundary_ops`,
     `padded_ratio`, W4/group-quant indicators, fallback/hybrid reasons;
   - attribute compiler-inserted boundaries to `compiler_rtl_adjacent` (`path=shared`);
     hybrid/fallback reason labels are inferred from package layer fields/runner mirrors
     (`reason_provenance`); 1x1/unit-stride CONV2D IM2COL_NEEDED hybrids use the runtime
     `pad_2d_cpu_prepass` fast path label rather than `im2col_materialize_patch_buffer`.
2. **Linux path** (`adapter_analysis`, `driver_analysis`, optional `driver_probe`):
   - ORT/ET partitioner decisions, compiler CPU-layer blockers, layout/FP32/copy-pass
     estimates, session fast-path eligibility, host mock session boundary wall;
   - attribute kernel hypotheses to `kernel_driver` (`path=linux`), adapters to
     `runtime_adapter_code` (`path=linux`), shared session/runner code to
     `shared_common_library:driver/common` (`path=linux`, stack=linux).
3. **Current bare-metal main path** (`baremetal_analysis`):
   - read `model_baremetal.static_pool_checks`, `host_runner_probe` (`runner_run` and
     `batch` 0-ULP/gold checks, scheduler pool bytes `sizeof(device)+BO+job` <=16 KiB,
     static slot enforcement, `shared_model_buffer_load`), `cross_compile_audit`
     (cached once per tree), and
     `static_audit.current_main_static` markers;
   - attribute backend/current-main findings to `baremetal_specific_code`
     (`path=baremetal_main`), shared static pools / descriptor-buffer risk to
     `shared_common_library:driver/common` (`path=baremetal_main`, stack=baremetal);
     never use `kernel_driver` for bare-metal;
   - treat `c_sw` as host software-tier context only (`shared_common_library:c_sw_host_runtime`,
     `path=host_c_sw`), not as current bare-metal main or LXSL firmware metrics.
4. **Use both configs when useful**: run `--config sensitivity` for geometry/padding
   A/B comparisons (W4A8 group-size 16 models fail compile at `tile_k=32`; 32-wide tile
   constraints produce CPU fallbacks such as `hw_constraints_not_met:*`).
5. **Emit findings** via `make_finding` + `emit_findings`; include `model`, `family`,
   `config`, `layer`, `component`, `layer_id`, `stack`, `path_relevance`, evidence,
   locations, metrics, recommendation. Family-specific scripts can live under
   `test/profiling/` and consume the shared profile JSON.

---

## 7. Verification Status, Smoke Run & Known Limitations

Verified baseline smoke command (saved under `build/profiling/toolkit_smoke/`) and targeted
hardening regression command (saved under `build/profiling/toolkit_hardening/`):
```
python3 test/profiling/profile_model.py \
  --model dlinear_mlp,dlrm_recommender,smollm2_w4,resnet18 \
  --config baseline --driver-probe --verify \
  --output-dir build/profiling/toolkit_hardening/smoke
```
Reference smoke command (saved under `build/profiling/toolkit_smoke/`):

```sh
python3 test/profiling/profile_model.py \
  --model resnet18,bert_base,vit_b16,resnet18_w4,dlinear_mlp \
  --config baseline --driver-probe --verify \
  --output-dir build/profiling/toolkit_smoke
```

Checks performed on baseline smoke runs (and separately verified across all 41 manifest
models at baseline: 0 errors, 41/41 host mock runner probes run/batch 0-ULP):

- compile + per-layer structure for all selected models,
- `c_sw` phase/per-layer runtime stats + 0-ULP check vs `GoldenTileEmulator`,
- adapter partitioner + boundary analysis (host-level),
- current bare-metal main static audit + shared static pools/backend/freestanding lint,
- cached RV32 cross-compile of `driver/common` + `backend_baremetal.c` (9/9 objects,
  no forbidden heap/libc symbols),
- host mock static-profile runner probe: scheduler pool (`sizeof(device)+BO+job slot
  pools`, excluding other driver/common static BSS arrays) <= 16 KiB, single runner
  slot enforced, `runner_run` and `runner_run_batch_bo` 0-ULP vs emulator,
  `litenpu_model_load_buffer(copy_pkg_blob=false)` OK.

Known limitations / expected failures:

- `--config sensitivity` (tile_k=32) fails compile for the four W4A8 group-quant models
  whose group size is 16 (`resnet18_w4`, `yolov8n_w4`, `vit_w4`, `smollm2_w4`):
  `group_size=16 must be ... a multiple of tile_k=32` (compiler restriction).
- Sensitivity geometry also produces many CPU fallback layers on several models
  (`TRANSPOSE_2D`, `CONCAT`, `SLICE`, etc. `hw_constraints_not_met:*`); reported, not hidden.
- ORT/ExecuTorch analysis is host-side ONNX node/partitioner level; real ExecuTorch Edge
  dialect / ORT plugin execution requires optional `torch`/`executorch`/ORT SDK
  (availability reported).
- Shared `driver/common/litenpu_runner.c` keeps baked HW graph descriptors
  (`runner->desc_buf`: static `g_static_runner_descs`, caller static desc, or heap
  `r->heap_descs`) disjoint from runtime/hybrid streaming scratch
  (`runner->stream_desc_buf`: per-runner `static_stream_descs` or heap
  `r->heap_stream_descs`), so default `enable_hw_baking=true` safe on repeated runs and
  batches with hybrid layers. The host mock runner probe exercises that production
  baked path; `descriptor_buffer_aliasing_paths` and findings report both path classes
  explicitly if stream emission ever reuses `runner->desc_buf`.
- `c_sw` is a coarse host software-HAL model: small CPU fallback/prepass/compact/cache-sync
  counters are ~1 cycle per runtime call, GEMM cycles use logical `eff_m` rather than
  padded `tile_m`, and alias layers are separated from actual CPU fallback; do not compare
  sensitivity total cycles against baseline as end-to-end speedup.
- `driver_probe` failed runs are excluded from boundary overhead/derived metrics and mark
  `available=false` when all runs fail; host wall timings include mock tile emulation and
  are not silicon latency. `logical_fp32` preserves INT32 index inputs and only applies
  FP32 boundary conversion to INT8/UINT8 tensors.
- Structural `hybrid_reasons`/`fallback_reasons` are inferred from package layer fields
  and runner mirrors (`reason_provenance`), not compiler exception text; 1x1 CONV hybrids
  are labeled `pad_2d_cpu_prepass` to match the runtime fast path.
- The `baremetal_main_litex_dual_cache_flush_cost` blocker is inactive at the toolkit
  default `l2_size_bytes=0`; pass `--l2-size-kb > 0` to model an L2-enabled SoC
  (`CONFIG_L2_SIZE>0`), which also disables the bare-metal main zero-copy coherent gate.
- Current bare-metal main static audit is source/marker level; host mock runner probe
  uses `backend_mock.c`/`mock_tile_exec.c` so real CSR MMIO, IRQ/WFI latency, CPU D-cache
  and L2 flush costs are not included. RV32/FPGA/RTL cycle-accurate execution is out of
  scope; the RV32 cross-compile audit does not link a full LiteX SoC image.
- No production files were changed; all toolkit code lives under `test/profiling/`.
