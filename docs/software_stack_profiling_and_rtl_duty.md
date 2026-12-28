# Software-Stack Performance Profiling and RTL Duty-Cycle Interpretation

This guide explains two closely related measurement workflows for LiteNPU:

1. **CPU/host software-stack profiling** — how to measure and compare the bare-metal, C library, and framework-adapter layers reproducibly on a host without an FPGA, using the same general methodology as previous branch-to-branch comparisons.
2. **RTL duty-cycle and utilization interpretation** — how to read `hw_cyc`, wall time, `duty_pct`, `GOPS_busy`/`GOPS_mean`, `GOPS_wall`, segmentation/sync counters, and on-chip placement effects on real hardware, how to measure them with the bare-metal and Linux/PCIe flows, and what these numbers do **not** mean.

The two halves are complementary: host profiling isolates software overhead that is independent of RTL; board telemetry shows how that overhead, plus device stalls and host/device overlap, translates into wall-clock throughput. Earlier `main` vs `experimental` comparison reports archived under the locally ignored `doc/` directory used the methodology described here; this document defines the reusable method and terminology, not those historical numbers.

> **Evidence boundary:** Host-side profiling and deterministic counter gates are pre-silicon engineering evidence. Board-level timing/sign-off is out of scope for the software-stack cleanup and is not claimed; only an explicit, separately documented board measurement would constitute board evidence. No board result is implied by host fake-backend/CSR-stub numbers, and `GoldenTileEmulator` or analytical roofline models are not board measurements.

---

## 0. Conventions and Toolchain Shortcuts

- Activate the environment from the repository root with `source env.sh`; use `python3` from that environment.
- Keep every generated package, object file, log, JSON result, and temporary harness under `${LITENPU_BUILD_DIR:-build}/` using repo-relative paths. No absolute paths are needed or permitted in scripts or documentation.
- Use environment variables for machine-specific paths and values: `$LITENPU_BUILD_DIR`, `$TARGET`, `$UART_PORT`, `$JTAG_CABLE`, `$LITENPU_MAIN_ROOT`, `$LITENPU_EXP_ROOT`, `$CC`, `$CXX`, `$LITENPU_CPU`, `$LITENPU_NPU_HZ` (optional explicit NPU-clock override or legacy fallback; runtime telemetry normally resolves the clock automatically from `litenpu_get_hw_info()` / monitor per-device `litenpu_monitor_get_hw_info()`).
- Never modify production code or tests to collect a measurement. Put throwaway harnesses, wrappers, and scripts under `$LITENPU_BUILD_DIR`, and use the tracked helpers and tests as source patterns or deterministic gates.
- Do not use slow Python `migen.sim` simulations for performance comparisons, and do not run large or multi-sample RTL simulations as a profiling shortcut. Use the bit-exact `GoldenTileEmulator`, static structural analysis, host C probes, and directed RTL tests only where a contract change requires them.

---

# Part I — CPU Performance Profiling Methodology

## 1. Measurement Layers and What Each Answers

LiteNPU's software stack is layered, and each layer has a different cost profile. Measure one layer at a time and compare branches **within the same layer**; absolute microseconds across layers are not interchangeable.

| Layer | Primary question answered | What executes | Main tracked helpers / sources |
|---|---|---|---|
| **Compiler / emulator / structural** | What graph, plan, placement, memory footprint, and operation counts will the runtime see? | Branch's own compiler; `GoldenTileEmulator`; static mirrors | `compiler/`, `test/profiling/structural.py`, `catalog.py`, `adapter_analysis.py`, `tools/capture_structural_baseline.py` |
| **Bare-metal stack** | How much CPU time is spent in `driver/common` + `backend_baremetal.c` + `demo/baremetal` flow per inference? | Real `driver/common/*.c`, real `backend_baremetal.c` or `mock://` runner probe; CSR/WFI/cache costs modeled or stubbed | `driver/common/`, `driver/backends/backend_baremetal.c`, `demo/baremetal/main.c`, `test/profiling/baremetal_runner_probe.*`, `test/test_rf_f1_runtime_perf.py` |
| **C library / runtime** | How much host CPU time is spent in load/session/context/runner/executor/scheduler/IO logic? | Real `driver/common/*.c` + deterministic fake kernel backend | `test/test_mf23_runtime_session.py`, `test/test_batch_group_submission.py`, `test/test_kernel_graph_cache.py`, `test/test_rf_f1_runtime_perf.py`, `test/test_exec_sync_cache.py`, `test/test_plan_cache_warm.py` |
| **Framework adapters** | How much overhead does the ORT custom-op or ExecuTorch backend add over direct C calls, including LOGICAL/FP32 boundaries and locks/allocations? | Real adapter source + runtime library + fake/mock backend | `adapters/onnxruntime/litenpu_ort_custom_op.c`, `adapters/executorch/litenpu_et_backend.cpp`, `test/test_adapter_io_limits.py`, `test/test_adapter_raw_logical_layout.py` |

**Rule of thumb:** use deterministic structural checks to explain *why* a regression exists, host fake-backend/CSR-stub timing to isolate *software CPU overhead*, and real hardware telemetry (Part II) to see the *combined* result.

---

## 2. Fair Cross-Branch Package and Stack Builds

### 2.1 Use each branch's own compiler and software

A fair branch comparison compares each branch as a complete software stack:

- Each branch compiles the **same ONNX model** with its **own compiler** into its **own package format**. Never feed one branch's `.pkg.bin` to another branch's library; package ABIs differ across branches.
- Use the **same model corpus** (`test/onnx_models/`, cached real models under `build/bench_cache/`, or the same explicit ONNX path) and the **same hardware context**:
  - geometry: `tile_m=tile_n=tile_k=16`, `simd_k=8`, `lanes_n=8`, `dma_bus_width=128` unless testing another geometry deliberately;
  - features: `FULL` for broad comparisons (and model-minimum masks when checking feature gating);
  - on-chip arena: e.g. `onchip_arena_bytes=65536` (64 KiB) as the primary placement-sensitive configuration, plus `0` to isolate placement from software runtime cost;
  - same `num_cores` and board target for board tests.
- Record the branch commit, package SHA-256 per model, compiler/feature/geometry/onchip settings, host CPU model, compiler version, and flags with the raw results.
- Compiling `onchip_arena_bytes` is easiest through the Python API; the CLI does not expose an on-chip override:

```sh
source env.sh
export LITENPU_BUILD_DIR="${LITENPU_BUILD_DIR:-build}"
export LITENPU_MAIN_ROOT="${LITENPU_MAIN_ROOT:?Set to the main worktree path}"
export LITENPU_EXP_ROOT="${LITENPU_EXP_ROOT:?Set to the experimental worktree path}"

# Run the same Python compile driver inside each branch's worktree.
# Output goes under that worktree's relative build directory.
python3 - <<'PY'
from pathlib import Path
from litenpu.common import HWFeature, HardwareConfig
from litenpu.compiler import compile_onnx_to_package

onnx_path = Path("<same_shared_model.onnx>")  # resolve to the same model file for both branches
out_dir = Path("build/swstack_pkgs")
out_dir.mkdir(parents=True, exist_ok=True)

for onchip_bytes, tag in ((65536, "oc64k"), (0, "oc0")):
    cfg = HardwareConfig(
        tile_m=16, tile_n=16, tile_k=16,
        simd_k=8, lanes_n=8, dma_bus_width=128,
        onchip_arena_bytes=onchip_bytes,
        features=HWFeature.parse("FULL"),
    )
    compiled = compile_onnx_to_package(str(onnx_path), hw_config=cfg)
    (out_dir / f"resnet8_{tag}.pkg.bin").write_bytes(compiled.pkg_bytes)
PY
```

For `main` versus `experimental`, assign separate worktrees via environment variables and compile in each worktree; do not compile both branches into the same package or object directory.

### 2.2 Build the branch's driver stack

Build once per branch, mode, and output directory:

```sh
# Production-backend host library (Linux `npu://` backend only by default)
make -C driver OUT_DIR="$LITENPU_BUILD_DIR/<branch>/driver" all

# Opt-in mock backend (`mock://`) for host probes/tests
make -C driver OUT_DIR="$LITENPU_BUILD_DIR/<branch>/driver_mock" \
    LITENPU_ENABLE_MOCK_BACKEND=1 all

# Adapters (ORT plugin C shim and ExecuTorch backend archive; see Makefile for prerequisites)
make -C driver OUT_DIR="$LITENPU_BUILD_DIR/<branch>/driver_mock" \
    LITENPU_ENABLE_MOCK_BACKEND=1 ort_plugin et_backend
```

ExecuTorch's real runtime/SDK is optional; full wrapper probes use `adapters/executorch/build_et_runtime.sh --driver-dir <dir> --output-dir <dir>` when an ExecuTorch source tree and Python environment with PyYAML are available. All outputs stay under `$LITENPU_BUILD_DIR`.

### 2.3 Clean build and header-dependency caveat

- Use a **distinct output directory per branch, backend mode, flags, and harness** (for example `$LITENPU_BUILD_DIR/compare/<branch>/<layer>/build`). This avoids stale objects and generated headers.
- Make-based one-off harnesses often do not track every dependency under `driver/include/`, `driver/include/internal/`, generated stubs, or the branch's headers. Switching branches or changing `HardwareConfig` can silently reuse incompatible objects. Clean the harness output directory before rebuilding after such a change.
- The tracked runner probe (`test/profiling/baremetal_runner_probe.py`) hashes the probe source, `driver/common/*.c`, and all header files into a stamp file, but custom Makefiles/scripts must either replicate header hashing or clean between runs.
- The driver `Makefile` uses per-mode object directories and relinks when `LITENPU_ENABLE_MOCK_BACKEND` toggles, but do not rely on that as a substitute for isolated cross-branch build directories.

---

## 3. Compiler, Emulator, and Structural Checks

Run deterministic checks first: they are fast, reproducible, and explain many CPU/runtime differences before timing anything.

```sh
source env.sh

# Deterministic structural baseline over representative models/configurations
python3 tools/capture_structural_baseline.py \
    --output "${LITENPU_BUILD_DIR:-build}/profiling/structural_baseline.json"

# Compiler diagnostics JSON (schema v1; counts only) and strict-HW gate
python3 compiler/cli.py \
    --model <model.onnx> \
    --output "${LITENPU_BUILD_DIR:-build}/pkgs/model.pkg.bin" \
    --features FULL --tile-m 16 --tile-n 16 --tile-k 16 \
    --simd-k 8 --lanes-n 8 --dma-bus-width 128 \
    --diagnostics-json "${LITENPU_BUILD_DIR:-build}/pkgs/model_diag.json" \
    --strict-hw

# Host 0-ULP verification on the canonical tiers
python3 test/verify_harness.py \
    --tiers ir,emulator,mockplan \
    --models resnet18,mobilenetv3_small,bert_base,vit_b16,yolov8n_w4 \
    --work-dir "${LITENPU_BUILD_DIR:-build}/harness_swstack"

# Multi-level real-model emulator report (accuracy + analytical roofline telemetry)
python3 bench/runners/cli.py \
    --backends emulator \
    --levels 1,2,3 \
    --models l2_resnet8_cifar_int8,l3_tinyllm_w4a8_grp,l2_mobilenetv2_int8 \
    --num-samples 1 \
    --features FULL \
    --output-dir "${LITENPU_BUILD_DIR:-build}/bench_emulator"

# Offline analytical roofline (zero-stall TileEngine model, not measured RTL)
python3 bench/analyze_bottlenecks.py \
    --suite roofline --features FULL \
    --work-dir "${LITENPU_BUILD_DIR:-build}/roofline"

# Feature compatibility matrix sweep
python3 test/model_matrix/run_matrix.py \
    --models resnet18,mobilenetv3_small,bert_base,vit_b16,yolov8n_w4 \
    --tiers ir,emulator,mockplan \
    --work-dir "${LITENPU_BUILD_DIR:-build}/model_matrix"
```

Key structural metrics to record (available through `test/profiling/structural.py`, `adapter_analysis.py`, `baremetal_analysis.py`, and `profile_structure()`):

| Category | Fields to record |
|---|---|
| Execution structure | `num_layers`/steps, HW/hybrid/CPU/alias layers, HW segments, `num_steps`, `hw_submission_estimate`, `pure_hw_single_seg`, CPU/hybrid reasons |
| Operations and padding | `logical_ops_per_inf`, `padded_ops_per_inf`, `padded_ratio`, layer-level op/dtype/shape/padding/quant metadata |
| Placement and memory | on-chip output/in/out2 layer counts, `onchip_bytes_used`, `required_onchip_kb`, `arena_bytes`, `pkg_bytes`, `weights_bytes`, non-weight metadata bytes, per-layer arena offsets |
| I/O contract | input/output sizes, `input_prepack_required`, prepack kind(s), prepacked logical vs `storage_bytes`, layout transpose/FP32 boundary requirements |
| Host boundary model | `estimated_copy_pass_count`, `estimated_copy_pass_bytes_total`/`estimated_copy_bytes_total`, static BO allocation estimate (calls/bytes by partition), direct-IO eligibility flags |
| Static runtime checks | bare-metal static pool/profile checks, runner/session/context static slot bounds, cross-compile/zero-heap audit (`baremetal_analysis.py`) |

**Important distinction:** these checks are deterministic model/compiler/runtime mirrors. `test/profiling/structural.py` mirrors runner-plan segmentation but does not execute hardware. `bench/runners/runner.py`'s `emulator` entry uses a first-order analytical cycle estimate (`padded_ops / 128`) for its cycle/GOPS fields, not measured RTL cycles. `GoldenTileEmulator.last_hw_cycles` is a tile-level compute-cycle estimate that excludes real DMA stalls, host gaps, and full-chip effects. The zero-stall `bench/profiler/roofline.py::theoretical_tile_fsm_breakdown` model is an ideal upper-bound analysis. None of these is a board duty-cycle measurement; see Part II.

---

## 4. Bare-Metal Stack Host Profiling

### 4.1 Two host harness patterns

There are two useful host patterns for the bare-metal stack. Choose based on what you need to isolate.

#### Pattern A — Fake-CSR host harness (real `backend_baremetal.c` + `driver/common`)

Compiles each branch's real `driver/common/*.c` and `driver/backends/backend_baremetal.c` as a host program:

- Do **not** link `driver/backends/linux_platform.c` or `linux_file_io.c`; there must be no host platform-hooks provider so `driver/common` uses its static bare-metal pools (`-DLITENPU_PROFILE_BAREMETAL=1`).
- Provide minimal stub headers matching the generated bare-metal names (`<generated/soc.h>`, `<generated/csr.h>`, `<generated/mem.h>`, `<system.h>`, and the demo's generated default-model header if compiling `demo/baremetal/main.c` directly). Stub CSR read/write helpers implement a **zero-HW-compute fake CSR bank**:
  - capability CSRs encode the real `HardwareConfig` you are comparing (`ABI_VERSION`, `simd_k`, `lanes_n`, `dma_bytes`, `tile_m/n/k`, `num_engines`, `DTYPE_MASK`, `FEATURE_MASK`, `TOPOLOGY_INFO` including on-chip KiB, VRAM size);
  - writing `CMDQ_WPTR` immediately advances `CMDQ_RPTR` and `CMDQ_COMPLETED_SEQ` to the last `IRQ_FENCE` descriptor and marks completion/IRQ status, so **hardware execution time is zero**, while CSR polling, descriptor submission, BO allocation/sync, cache-maintenance stubs, plan/graph/runner/session code all execute for real;
  - `PERF_CYCLES`/`PERF_STALL_CYCLES` can return fixed/derived values (e.g. zero or a deterministic model), and remove cache/IRQ costs if desired.
- Mirror the `demo/baremetal/main.c` flow: `litenpu_open_uri("baremetal://0")`, `litenpu_runner_create`, BO allocation, warm `litenpu_runner_run`, first/cold run, and `litenpu_runner_run_batch_bo` (batch=4) service body. Count CSR reads and `mem_sync64`/cache-flush calls where the stub records them.
- Compile with the branch's headers and `-DLITENPU_PROFILE_BAREMETAL=1`; consider `-U__linux__` if you want freestanding conditionals to match the target build. Use `-O2` consistently across branches, and compile/link each branch's sources into its own output tree.

What stays real: `driver/common` (package loading/validation, runtime/model/workspace, runner, executor, scheduler, layout/prepack, BO/range-sync logic), `backend_baremetal.c` allocator, CSR protocol, and Python-free C timing harness.
What is mocked: hardware tile compute/DMA timing, CPU cache/flush hardware instructions (stubbed or counted), IRQ/WFI timing, and LiteX timer peripheral cost.

#### Pattern B — `mock://` runner probe (tracked helper)

`test/profiling/baremetal_runner_probe.py` / `.c` compiles `driver/common/*.c` + `driver/backends/backend_mock.c` + `mock_tile_exec.c` with `-DLITENPU_PROFILE_BAREMETAL=1`, without Linux platform hooks, and exercises `litenpu_open_uri("mock://")` → `litenpu_runner_create` → `litenpu_runner_run` → `litenpu_runner_run_batch_bo` with baked graph descriptors.

```python
from pathlib import Path
import numpy as np
from litenpu.compiler import GoldenTileEmulator
from test.profiling.baremetal_runner_probe import run_baremetal_runner_probe
from test.profiling.structural import compile_entry
from test.profiling.catalog import select_models, build_hw_config

entry = select_models(models=["resnet18"])[0]
hw_cfg, _ = build_hw_config(entry, config="baseline")
compiled, _, _ = compile_entry(entry, hw_cfg)
emu = GoldenTileEmulator(compiled.pkg_bytes, hw_config=hw_cfg)
q_in = np.zeros(int(compiled.header.input_bytes), dtype=np.uint8)
expected = emu.run(q_in)
result = run_baremetal_runner_probe(
    compiled, hw_cfg, q_in, expected,
    cache_dir=Path("build/profiling/runner_probe"),
)
```

This probe verifies static pool behavior, baked execution, batch output 0-ULP, and host wall-clock timing. It **replaces** `backend_baremetal.c`, so MMIO, CSR polling, IRQ/WFI, D-cache/L2 flush costs, and real hardware time are **not** included.

### 4.2 Metrics to record for bare-metal

- `runner_create` / model load time (separate from warm run), cold first run vs warm steady-state run.
- Per-inference warm run µs (`litenpu_runner_run`), batch-call µs and µs/inference (`run_batch_bo`, batch=4 or 8), per-frame overhead.
- Per-inference counters: jobs/segments, submitted descriptors, CSR reads, `mem_sync`/cache-flush calls and bytes, BO allocations/sync bytes, `pure_hw_single_seg`, `prepack_kind`, CPU fallback layers.
- Optional static-profile fields: `LITENPU_RUNNER_STATIC_MAX_SLOTS` exhaustion behavior, static BO/job/device pool usage, zero-heap cross-compile audit result.
- Package-level structure from Section 3 for the same model/geometry/onchip.

### 4.3 gprof and RV32 proxies

- **gprof:** rebuild the host fake-CSR harness with `-pg -O2 -fno-omit-frame-pointer`, run a representative iteration count under `$LITENPU_BUILD_DIR/<layer>/gprof`, and archive `gprof` flat-profile output. This identifies *symbol-level* CPU work (plan decode, CRC, sync tracker, layout/copy loops, scheduler scans). It excludes device stalls and may misattribute inlined/static functions; use it to rank software hotspots, not to claim board latency.
- **RV32 static footprint:** cross-compile the branch's freestanding `driver/common` + `backend_baremetal.c` (+ `demo/baremetal/main.c` if desired) with `riscv64-unknown-elf-gcc` (`-march=rv32im -mabi=ilp32`, `-O2`, `-ffreestanding`, `-DLITENPU_PROFILE_BAREMETAL=1`), then measure `.text`/`.rodata`/`.data`/`.bss` with `riscv64-unknown-elf-size` and check undefined heap/libc symbols with `riscv64-unknown-elf-nm`. `test/profiling/baremetal_analysis.py::baremetal_cross_compile_audit()` automates the freestanding compile and forbidden-symbol audit and caches under `build/profiling/_cache/baremetal_cross/`.
- **QEMU user-mode proxy (optional):** build RV32IMA user-mode binaries against the same C sources and run under `qemu-riscv32` for relative CPU-work trends when an RV32 toolchain/QEMU is available. QEMU is **not cycle-accurate** and VexRiscv timing differs; use it only to confirm that host-observed C workload trends (loops, byte scans, plan decoding) also appear on a 32-bit slow-core target.

---

## 5. C Library / Runtime Host Profiling

### 5.1 Fake kernel backend design

Link each branch's real `driver/common/*.c` with a deterministic fake backend that implements both `litenpu_backend_ops_t` and `litenpu_kernel_backend_ops_t`:

- **Installation options:**
  - Host builds discover kernel ops through the explicit link-time registry section `litenpu_reg_backends` (`litenpu_backend_registration_t` with `get_ops` and `match_kernel_ops`, emitted via `LITENPU_LINK_SECTION_ENTRY(LITENPU_BACKEND_REG_SECTION)`); tracked C probes define a strong `litenpu_npu_dev_match_kernel_ops()` (or equivalent match callback) returning the fake `litenpu_kernel_backend_ops_t` for their `fake_ops` identity.
  - Direct library harnesses then call `litenpu_open_with_backend(&fake_ops, &ctx, true, &dev_cfg, &dev)`; URI-based code (including framework adapters) registers the same entry under a test scheme and opens it through `LITENPU_DEVICE_URI=<test-scheme>://...` or an explicit URI attribute.
- **`litenpu_backend_ops_t` responsibilities:**
  - `name`, `open`/`close`, `get_num_cores`, `get_core_topology` (fill `litenpu_core_caps_t` with exact geometry/features/on-chip/VRAM for the comparison config);
  - `mem_alloc64` / `mem_free64`: allocate real host memory for BOs, return deterministic device addresses, track live BO count/bytes and allocation calls; support failure injection;
  - `mem_sync64`: record every call with address/offset/size/direction, count zero-size calls, validate bounds; optionally record whether range equals whole BO;
  - `now_us`: deterministic monotonic microsecond clock (or a fixed counter) so stats/elapsed fields are predictable in counter tests.
- **`litenpu_kernel_backend_ops_t` responsibilities (via `litenpu_npu_dev_match_kernel_ops()` identity match):**
  - `query_device_info` / optional `query_device_stats`;
  - `graph_create` / `graph_destroy`: copy or validate the graph descriptor and return fake handles; count live graphs and create/destroy calls;
  - `submit_graph_ext`: count submissions, return a synthetic fence immediately (or configurable pending/poll behavior);
  - `submit_batch_ext`: count batch submissions, item count, max batch size, and return a group fence; optionally return `NULL` function pointer to test serial fallback;
  - `poll_fence_ext` / `wait_fence_ext`: count poll/wait calls, return `LITENPU_POLL_DONE`/`LITENPU_OK`, and report configurable `hw_cycles_out`/`stall_cycles_out` (zero or deterministic for isolated software timing).

Tracked tests under `test/` are executable reference patterns for this exact pattern (see `test/test_mf23_runtime_session.py`, `test/test_batch_group_submission.py`, `test/test_kernel_graph_cache.py`, `test/test_rf_f1_runtime_perf.py`, `test/test_kernel_profile_consistency.py`). Do not modify them for benchmarking; copy or reimplement the minimal harness under `$LITENPU_BUILD_DIR`.

What stays real: public `litenpu.h` APIs, package load/validation/diagnostics, plan/model/workspace caches, session/context/runner/executor/scheduler, BO metadata/pin/range-sync planning, layout/prepack/quantization, direct-IO eligibility/liveness, adapter code (when profiling adapters).
What is mocked: kernel ioctl/mmap/POLL/IRQ latency, real DMA/cache maintenance, real hardware compute time. The fake backend gives a **CPU-side lower bound** for runtime overhead, not end-to-end device latency.

### 5.2 Harness modes

Cover these dimensions explicitly rather than mixing them:

- **I/O path:** `raw_host` (caller-managed host buffers with `litenpu_tensor_view_t.data`) vs `raw_bo` (caller-allocated BOs with BO-backed views) to separate direct-IO/BO binding costs from staging copies.
- **Execution API:** session sync (`litenpu_session_run`), context sync (`litenpu_context_run`), async submit/poll/wait, batch (`run_batch`, `GROUP_WAIT`), batch-BO direct paths.
- **Warm vs cold:** warm up 1–2 calls before timing; separately measure model load, session/context creation, first-run lazy allocations, and long-run steady-state (e.g. 1000 iterations) to detect leaks/rollback.
- **Model residency:** single model, multi-model interleaved and grouped (M2/M4), multiple sessions/contexts of one model (N=1/2/4), shared handle across threads for adapter scaling.
- **Configuration:** `onchip=64 KiB` and `onchip=0`; `features=FULL`; same geometry as the bare-metal comparison.

### 5.3 Timing protocol

For CPU-side host timing, measure **thread CPU time** rather than wall time so OS scheduling jitter does not dominate short calls:

- In a C harness, wrap only the timed loop with `clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t0)` / `clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t1)` (exclude setup/teardown/verification and print JSON to stdout or a log file).
- Report **ns or µs per inference/call**, with warmup before measurement and several independent repetitions:
  - example protocol: warm up 2–5 calls; 3–5 process-level reps; 100–300 iterations per rep for single-model runs (fewer for large models; ensure total time exceeds timer noise); 5 reps and take the **median**, plus min/max for jitter assessment.
  - Report **branch ratios** (`exp/main`) and absolute medians; for low-microsecond paths, treat sub-1 µs differences as host noise unless counts and multiple reps agree.
- Pin the measurement to one CPU where supported: `taskset -c "$LITENPU_CPU" <binary>`, optionally with a real-time scheduler (`chrt -f 50 ...` when privileges allow). Interleave branch runs (A/B/A/B) within the same session to cancel CPU frequency/thermal drift.
- Keep C compiler/optimization flags identical (`-O2`, same `CC`); do not mix debug and release builds. Keep the same fake backend caps/feature masks and same model inputs.
- Keep work/output directories clean, and record raw JSON/logs under `$LITENPU_BUILD_DIR` for reproducibility.

### 5.4 Representative metrics

| Group | Metrics |
|---|---|
| Host latency | per-inference host CPU µs; model load + session/context create µs; cold first call vs warm; batch per-item µs; async submit vs wait/poll overhead; multi-model/multi-context per-inference µs and init total |
| Memory | warm host alloc calls/bytes, live host bytes, device/BO live calls/bytes/graphs, peak active BOs, teardown leaks (`live_graphs=0`, `live_bos=0`, `live_host_bytes=0`) |
| Kernel/backend operations (per inference or batch) | `graph_create`, `graph_destroy`, `submit_graph`, `submit_batch`, batch item count/max, `wait_fence`, `poll_fence`, `mem_sync` calls, `mem_sync` bytes, zero-size syncs, full-BO syncs, exact-range syncs, `mem_alloc`/`mem_free` |
| Runtime work | sync cache hits/misses, tracker resolves/to-range/from-range/add-slot, plan decode/inspect/unpack calls, stale scans, `slot_bo_ex` scans, copy-pass counts/bytes (`litenpu_runner_get_io_copy_stats` if using internal runner probes), `prepack` path, direct-IO eligibility |
| Structural | jobs/segments per inference, `pure_hw_single_seg`, on-chip layers/bytes, DDR arena bytes, package/weight/metadata bytes, CPU fallback layers |
| Adapter (Section 6) | adapter glue over direct call (ns/µs), per-call heap allocations/bytes, mutex lock/unlock count, `clock_gettime` calls, LOGICAL/FP32 vs RAW delta, handle init/model load/context create |

---

## 6. Framework Adapter Host Profiling (ONNX Runtime / ExecuTorch)

### 6.1 Building adapter harnesses

1. Build the branch's driver library with mock backend (`LITENPU_ENABLE_MOCK_BACKEND=1`) and the adapter objects/plugin (`ort_plugin`, `et_backend`) under `$LITENPU_BUILD_DIR/<branch>/...`.
2. Compile the adapter probe against the branch's `adapters/onnxruntime/litenpu_ort_custom_op.c` + `litenpu_ort_custom_op.h` (C API or `KernelComputeV2`) or `adapters/executorch/litenpu_et_backend.cpp` + header (`LiteNPUBackend::execute` standalone, or `LiteNPUETBackend::execute` with ExecuTorch runtime).
3. For an ORT `KernelComputeV2` probe without the full ORT SDK, use the minimal ORT C-API structs/stubs as in `test/test_adapter_io_limits.py` and call `litenpu_ort_custom_op_create/compute` or `KernelComputeV2` directly. For ET standalone, link `liblitenpu_et.a`; for the framework wrapper, build the ExecuTorch host runtime artifacts first (optional; skip wrapper timing if unavailable rather than substituting a different harness).

### 6.2 Backend and I/O modes

- **Mode 1 — zero-cost fake kernel backend:** register a test-scheme backend implementing `litenpu_backend_ops_t` + `litenpu_kernel_backend_ops_t` with immediate-done submits and counted ops; open via `LITENPU_DEVICE_URI=<scheme>://...` (or the adapter's `device_uri` attribute). This isolates adapter + runtime CPU overhead with zero tile work.
- **Mode 2 — `mock://` with zero-tile wrapper:** use a link-time wrapper or test-local replacement of tile execution so `mock://` URI parsing, BO allocation, `mem_sync`, CSR/command-ring mock plumbing stay active while tile math is skipped. `mock://` accepts query parameters such as `cores=`, `features=`, `onchip_kb=`, `device_local=`, `vram=`.
- **Mode 3 — real `mock://` software tile:** retains the full software tile executor (`mock_tile_exec.c`) to verify tile-call counts and end-to-end 0-ULP; useful when comparing branch behavior with equal tile work, though host software tile math is not hardware speed.
- **I/O modes:** RAW INT8 views vs LOGICAL FP32 views (framework wrappers set `LITENPU_IO_LAYOUT_LOGICAL`; framework wrappers build logical host views without a BO, so staging/quant/layout conversion and runner arena copies are included; direct C/standalone tensor-view APIs can pass BO-backed RAW views unchanged). Test the same input/output layout and `fallback_policy` on both branches; a fair comparison needs both branches able to execute the model (for example `auto_cpu`, or remove CPU-only layers from the comparison set).
- **Paths to compare:** direct C baseline (`litenpu_context_run` or session), ORT C-API `litenpu_ort_custom_op_compute`, ORT kernel `KernelComputeV2`, ET standalone `LiteNPUBackend::execute`, ET wrapper `LiteNPUETBackend::execute`. Compute **adapter glue = adapter path − direct path** on the same model, branch, IO mode, and backend mode; do not attribute runtime differences to the adapter without subtracting the direct call.
- Also exercise batch (`litenpu_ort_custom_op_compute_batch` / `litenpu_context_run_batch`), async via ET `execute_async`/`wait`, and 2-thread shared-handle scaling where relevant.

### 6.3 Adapter metrics and probes

- **Allocations:** link probe binaries with `-Wl,--wrap=malloc,--wrap=calloc,--wrap=realloc,--wrap=posix_memalign` and, for C++, provide `operator new`/`new[]`/`delete` hooks to count per-call allocations/bytes. The tracked probes in `test/test_adapter_io_limits.py` and `test/test_adapter_raw_logical_layout.py` demonstrate the wrapper pattern and prove zero per-execute allocation in steady state. Measure warm calls after handle/model creation separately from cold lazy setup (view buffers/context growth).
- **Lock/contention counts:** in a scratch probe, link with `-Wl,--wrap=pthread_mutex_lock,--wrap=pthread_mutex_unlock` (or provide test-local counter stubs) to count lock pairs per call for direct vs ORT vs ET; verify they are outside/inside execute critical sections as expected and measure 2-thread throughput scaling (wall time per call with a persistent worker per thread).
- **View/call counts:** `test/test_adapter_raw_logical_layout.py` demonstrates `-Wl,--wrap=litenpu_context_run` to capture the exact input/output views and count `litenpu_context_run` calls; use this to verify layout/dtype forwarding and per-call runtime calls without modifying adapter source.
- **Init and load decomposition:** separate handle init (device open + package load + context creation) from model load/package validation and from cold first execute; record package bytes and package format.
- **Wall/CPU timing:** use the same pinned-CPU, warmup, reps, median/min, and branch-ratio protocol as Section 5. Adapter glue on fast paths can be tens of nanoseconds to a few microseconds; require repeatability across reps before claiming a difference.

---

## 7. Deterministic Counters, Test Probes, and Test Economy

### 7.1 Existing compile-time counters and test hooks

LiteNPU includes compile-time gated counters and test-only instrumentation that are compiled out in production:

| Hook | Where / how enabled | What it counts |
|---|---|---|
| `LITENPU_TEST_PLAN_CACHE_COUNTERS` | `-D...`; extern counters declared in `driver/include/internal/litenpu_plan_cache.h` (implemented in `litenpu_plan_cache.c`); used by `test/test_plan_cache_warm.py` | plan wire unpack step/access, constants decode, op-record decode, `inspect_plan` calls |
| `LITENPU_TEST_EXEC_SYNC_COUNTERS` | `-D...`; extern counters in `driver/include/internal/litenpu_executor.h` / `litenpu_runtime.h`; used by `test/test_exec_sync_cache.py`, `test/test_rf_f1_runtime_perf.py` | workspace steps sync cache hits/misses, first-validation calls, tracker resolve/to-range/from-range/add-slot, workspace sync-begin, stale full scans, slot_bo_ex scans |
| `LITENPU_PROFILE_ENABLED=1` | `-D...`; caller-owned `litenpu_profile_counters_t` via `driver/include/internal/litenpu_profile.h` (`LITENPU_PROFILE_MARK/COUNTER/ADD`) | schema v1 phase marks and counters (descs baked/streamed/submitted, BO alloc/free, sync bytes, HW/CPU-fallback layers, async submits/waits, batch items, pool static/dynamic claims, deferred pushes, watchdog resets, errors); default disabled = zero code/data |
| Kernel-graph CRC instrumentation | test-only link/copy instrumentation in `test/test_kernel_graph_cache.py` (wraps/copies `litenpu_runner_crc32` definition to count hot-path calls) | descriptor CRC computations cold vs warm, key-cache invalidation behavior |
| Fake kernel backend counters | harness-local struct as in `test/test_mf23_runtime_session.py`, `test/test_batch_group_submission.py`, `test/test_kernel_graph_cache.py` | graph create/destroy/live, submit_graph/submit_batch/batch items, wait/poll, mem_sync calls/bytes/zero-size, mem_alloc/free, host alloc/free/live, BO live bytes/count |
| Adapter test probes | `-Wl,--wrap=...` allocation wrappers, `operator new`, `__wrap_litenpu_context_run`, ORT/ET stub contexts in `test/test_adapter_io_limits.py`, `test/test_adapter_raw_logical_layout.py` | warm heap alloc count/bytes, view metadata forwarding, >16 IO paths, context/view reuse |
| Public runtime stats | `litenpu_run_stats_t`, `litenpu_device_stats_t`, `litenpu_sched_stats_t` (internal header) | `elapsed_us`, `hw_cycles`, `stall_cycles`, logical/padded ops, layers; `submitted_jobs`, `completed_jobs`, `failed_jobs`, `peak_qdepth`, per-core completed, `peak_in_flight_descs`, `irq_wakeups` |

### 7.2 Deterministic counter gates vs timing gates

- **Use deterministic counter/structure gates for regression protection:** exact assertions such as warm `graph_create/destroy == 0`, warm host allocation `0`, expected `submit_graph`/`submit_batch` counts per inference, `mem_sync` call/byte budgets, exact-range vs sentinel-zero syncs, cache hit/miss expectations, `pure_hw_single_seg`/segment counts, on-chip bytes/arena sizes, and zero leaked graphs/BOs/host buffers after teardown. These are reproducible across hosts and are what the tracked test suites assert.
- **Treat timing as trend/noise evidence unless a generous, documented threshold is justified:** host µs varies with CPU model, frequency scaling, libc/compiler version, and background load. Use pinned CPU + CPU-time + median/min + interleaved A/B ratios, archive raw JSON, and gate only on large, repeatable regressions with documented hardware/protocol; never gate exact µs in a portable test. For adapter glue differences below roughly ±1–4 µs, require multiple confirming measurements or deterministic lock/alloc/count deltas.
- **Test economy:** implementation changes verify only the minimal affected tests once; logs/artifacts stay under `$LITENPU_BUILD_DIR`/relative `build/`; independent verification reuses prior green evidence with covered-file hashes (label `reused-with-hash`) and fresh-runs only affected tests and mandatory gates; reports distinguish `fresh`, `reused-with-hash`, and `skipped` with reasons. See `test/README.md` and `docs/verification_guide.md`.

---

## 8. Quick Representative Subset vs Full Matrix

Profiling every model at every layer is unnecessary for most changes. Use a small representative subset for iteration and reserve the full matrix for milestone/phase verification.

**Suggested quick representative subset (same model names across layers where possible):**

| Layer | Representative models / coverage |
|---|---|
| Structural | `l2_resnet8_cifar_int8` (CNN, ONCHIP/prepack), `mobilenetv3_small` proxy or `l2_mobilenetv2_int8` (CNN, depthwise/placement-sensitive), `l3_tinyllm_w4a8_grp` (W4A8/group-quant), `gpt2_small` (hybrid/transformer proxy), plus one W4 proxy (`yolov8n_w4` or `vit_w4`) |
| Bare-metal host | `l2_resnet8_cifar_int8`, `l3_tinyllm_w4a8_grp`, `gpt2_small`, `vit_b16`; `onchip=64 KiB`, optionally `onchip=0`; single run + batch=4 |
| Library host | `l2_resnet8_cifar_int8`, `mobilenetv3_small` (or `l2_mobilenetv2_int8`), `l3_tinyllm_w4a8_grp`, `gpt2_small`, `bert_base`; `raw_host` and `raw_bo`; sync + batch + async on pure-HW single-segment models |
| Adapters | `l2_resnet8_cifar_int8`, `l3_tinyllm_w4a8_grp`, `gpt2_small`; direct + ORT C-API + ET standalone, `raw` and (for a CNN) `logical/FP32` |
| Correctness / oracle | `test/verify_harness.py` required set (`resnet18,mobilenetv3_small,bert_base,vit_b16,yolov8n_w4`) and `test/model_matrix/run_matrix.py` |

**Full matrix:** the 10 Level 1–3 real models (`bench/models/zoo.py` / `bench/runners/cli.py --levels 1,2,3`) plus the 41-model ONNX proxy catalog (`test/onnx_models/manifest.json` via `test/profiling/catalog.py` and `test/model_matrix/run_matrix.py`), across representative `onchip=64 KiB` and `onchip=0` configurations. Full sweeps are slower; run them at phase milestones, not on every edit.

### Where tools and archives live

| Purpose | Location |
|---|---|
| Static structural / catalog / adapter / bare-metal analysis | `test/profiling/` (`structural.py`, `catalog.py`, `adapter_analysis.py`, `baremetal_analysis.py`, `baremetal_runner_probe.*`) |
| Deterministic structural baseline | `tools/capture_structural_baseline.py` → `build/refactor/baseline/structural_baseline.json` |
| Boundary / contract / ABI checks | `tools/check_layers.py`, `tools/gen_contracts.py --check`, `test/test_architecture_boundaries.py`, `test/test_phase6_lint_rules.py` |
| Canonical 0-ULP tiers | `test/verify_harness.py` (`ir`, `emulator`, `mockplan`) |
| Model compatibility matrix + throughput estimates | `test/model_matrix/run_matrix.py`, `test/model_matrix/fps.py` |
| Benchmark suite, roofline, bottleneck analysis | `bench/runners/cli.py`, `bench/analyze_bottlenecks.py`, `bench/profiler/roofline.py`, `bench/profiler/log_parser.py` |
| Bundle preflight / golden reconstruction | `deploy/build_hw.py`, `deploy/bundle.py`, `bench/run_hw_test.py` |
| Demos / board POST | `demo/baremetal/`, `demo/riscv_linux/`, `demo/pcie_linux/`, `demo/app_common/` |
| Local profiling/probe archives | ignored `build/` subdirectories (scripts, harnesses, raw JSON/logs); historical comparison reports under ignored `doc/` — not tracked release evidence |
| Tracked docs | `docs/` (including this document), package READMEs (`core/`, `driver/`, `test/`, `bench/`, `demo/`) |

### Limitations

- Host x86_64 timings reflect relative host CPU work; RV32/VexRiscv at 100 MHz will weight byte/nibble loops, plan scanning, metadata validation, and event polling much more heavily. Treat host ratios as directionally informative, not as board ratios.
- Fake kernel/fake CSR/mock backends exclude real kernel ioctl/mmap/poll/IRQ latency, DMA transfers, D-cache/L2 flush instructions, bus/Wishbone costs, and hardware compute time. They do include the actual C code paths and can isolate CPU-side regressions cleanly.
- Mock tile math runs on the host CPU and is not representative of hardware throughput; use real `mock://` mainly for correctness and tile-call-count parity, not speed.
- Structural mirrors and analytical roofline/emulator cycles are models, not measured RTL. They must be labeled as analytical/structural.
- No board claim: host measurements are not a board sign-off. Real board timing requires a separately documented board measurement and is not claimed here.

---

# Part II — RTL Duty-Cycle and Utilization Interpretation

## 9. Definitions and Timing Model

LiteNPU hardware telemetry has three distinct time bases that must not be conflated:

1. **Hardware active cycles (`hw_cyc` / `hw_cycles`)**: NPU-clock cycles during which a `TileEngine`'s `CommandRing`/engine is processing submitted descriptors (from dispatch through final fence/drain, resetting at the next idle-to-busy transition). On the `CommandRing` path, `PERF_CYCLES` exposes `batch_cycles` and `PERF_STALL_CYCLES` exposes `batch_stall_cycles`; the single-tile CSR path uses `perf_cyc_reg`/`perf_stall_reg`. New bitstreams also expose read-only hardware info/telemetry CSRs: `INFO_HW_INFO` (`0xDC`, flags `CLOCKS_VALID` bit 0, `MONOTONIC_TELEMETRY` bit 1, `CLOCK_DOMAIN_ASYNC` bit 2, `CONFIG_ID_VALID` bit 3, ABI version `1` in bits `[15:8]`), `INFO_NPU_CLK_HZ` (`0xE0`), `INFO_SYS_CLK_HZ` (`0xE4`), `INFO_HW_CONFIG_ID` (`0xE8`), and 64-bit monotonic lifetime `TOTAL_BUSY_CYCLES_{LO,HI}` (`0xEC`/`0xF0`) / `TOTAL_STALL_CYCLES_{LO,HI}` (`0xF4`/`0xF8`). Old `0x00..0xD8` CSRs are unchanged and `LITENPU_REG_BANK_BYTES = 0xFC`. A driver/runtime call's `litenpu_run_stats_t.hw_cycles` is the sum of hardware cycles reported for the segments/jobs of that call; `stall_cycles` is the subset where DMA fetch/data or write-drain stalled. `hw_cyc` is **device active cycles**, not compute-only MAC cycles and not wall time.
2. **Wall elapsed time (`elapsed_us`)**: measured by the runtime's `now_us()` hook (bare-metal timer/`rdcycle`, Linux monotonic clock, or test fake clock) around the runtime call/batch/context execution. It includes hardware execution, descriptor submission, host monitoring/wait, boundary synchronization, layout/prepack/copy work, and any queue gaps or CPU fallback inside the timed scope — depending on the API entry point and harness scope.
3. **Work units**: `logical_ops` (unpadded model operations; multiply-add counted as 2 ops) and `padded_ops` (tile-padded slot operations executed by hardware). `logical_ops` measures useful model work; `padded_ops` measures issued tile slots including padding.

| Quantity | Definition / current telemetry name |
|---|---|
| `N` | `num_cores` (independent `LiteNPUCore`/`TileEngine` instances; each job is dispatched to one core) |
| `f_npu` | NPU clock frequency in Hz; equals system clock unless the target uses an independent `cd_npu`/`npu_clk_freq`. Runtime consumers resolve it automatically from `litenpu_hw_info_t` (`litenpu_get_hw_info()`; monitor per-device `litenpu_monitor_get_hw_info()`) when `LITENPU_HW_INFO_FLAG_CLOCKS_VALID` is set and `npu_clk_hz > 0`; on legacy/invalid INFO both public clocks are `0` (the API never guesses 100 MHz), so `csr.csv`/`hw_manifest.json` `npu_clk_freq` remains the build-time reference/legacy fallback. P2a migrated `post_linux`, `demo_linux`, `litenpu_demo_suite`, bare-metal `main.c`, and `run_onnx.py` to resolve the runtime NPU clock automatically via `litenpu_get_hw_info()` with `LITENPU_NPU_HZ` only as an explicit override/legacy fallback (bare-metal falls back to build-macro/sync clock, demo suite to its build-time fallback); `litenpu_diag` queries `litenpu_get_hw_info()` to display `npu_clk_hz`/`sys_clk_hz` when valid. P2b `litenpu_monitor` resolves clocks per device with priority `--npu-hz` > valid `LITENPU_NPU_HZ` > `hw-info` > assumed 100 MHz fallback (`npu_hz_estimated`/`(assumed)`/`npu_hz_source`). |
| `T_busy_core` | `hw_cyc / f_npu` — total hardware-active core time summed across all jobs/cores (units: core-seconds) |
| `T_wall` | `elapsed_us` converted to seconds for the timed scope |
| Aggregate duty | `duty_aggregate_pct = 100 × T_busy_core / T_wall` = `100 × hw_cyc × 10^6 / (f_npu × elapsed_us)`. This is the `duty_pct_x10` formula in `demo/app_common/litenpu_demo_suite.c` and the bare-metal WB bridge `duty=` output (aggregate, not divided by `N`). With `N > 1`, values above 100% mean multiple cores were active concurrently. |
| Average per-core duty (`duty_avg`) | `duty_avg_pct = 100 × T_busy_core / (N × T_wall)` = `duty_aggregate_pct / N`. This is the `duty_avg` field in `demo/app_common/post_linux/post_linux_main.c` and `demo/app_common/demo_linux/demo_linux_main.c`. |
| Monitor utilization (`litenpu_monitor`, P1) | Per-core `busy_pct = clamp(100 × Δbusy_cycles / (Δt × f_monitor_hz), 0, 100)`. `overall_util_pct` = mean of clamped per-core values: `clamp(sum(clamped core busy_pct) / N, 0, 100)`; `aggregate_util_pct` = sum of clamped per-core values: `clamp(sum(clamped core busy_pct), 0, 100 × N)`. This is the clamped `duty_avg` vs clamped `duty_aggregate` pair; both require two valid samples (`utilization_valid:false`/warmup zeros on the first sample or after a reset). |
| Monitor PCIe link utilization (`litenpu_monitor`, P1) | `pcie_link_capacity_bytes_per_s = pci_link_speed_mts × 10^6 / 8 × pci_link_width` bytes/s per direction — full-duplex **raw** line rate with no 8b/10b or 128b/130b encoding/payload deduction. `h2c_link_util_pct` and `c2h_link_util_pct` each clamp `100 × directional rate / capacity` to 0..100; legacy `pcie_link_util_pct = max(h2c, c2h)` (not `pcie_bytes_per_s / capacity`). Link-level wire capacity, not useful payload throughput or NPU duty. |
| Parallelism (`parallel`) | `P = T_busy_core / T_wall = duty_aggregate_pct / 100` — effective number of concurrently active cores; bounded by `N` when jobs overlap. |
| `GOPS_busy` (also reported as `GOPS_mean`/busy performance) | `logical_ops / (T_busy_core × 10^9)` = `logical_ops × f_npu / (hw_cyc × 10^9)`. Current telemetry prints this as `GOPS_busy`; it measures throughput normalized by **active hardware time**, independent of host idle gaps. |
| `GOPS_wall` | `logical_ops / (T_wall × 10^9)` = `logical_ops / (elapsed_us × 1e3)`. This is what a host/application sees end to end (or within the measurement scope). Current telemetry prints `measured`/`logical GOPS` as `GOPS_wall`. |
| `GOPS_padded` | `padded_ops / (elapsed_us × 1e3)`. |
| `mac_util` | `100 × (logical_ops / 2) / (hw_cyc × simd_k × lanes_n × mac_mult)`, with `mac_mult = 2` for active W4A8 double-K and `1` otherwise. Measures useful MAC fraction of the active-cycle array slot capacity, averaged over cumulative active cycles; excludes wall idle and padding loss. |
| `stall_pct` | `100 × stall_cycles / hw_cycles` — hardware DMA/fetch/write-drain stalls as a share of active device cycles. |
| Per-job overhead | `overhead_us_per_job` approximates wall time not explained by active hardware work: e.g. `(elapsed_us − T_busy_core_us / N) / jobs` in `post_linux`, or a per-core span-adjusted form in `demo_riscv_linux` (`T_span_us = T_busy_core_us × max_core_jobs / sum_core_jobs`, then `(elapsed_us − T_span_us) / jobs`). These are scheduling/overhead indicators, not exact decompositions under imbalance. |
| Queue depth / balance | `peak_qdepth` (peak in-flight descriptors), `peak_in_flight_descs`, `active_jobs`, `per_core_completed[]`, `irq_wakeups`, and `balance = 100 × min_core_jobs / max_core_jobs` (`demo_riscv_linux`). |

### Core relationships

```text
T_busy_core_us   = hw_cyc * 1e6 / f_npu
duty_aggregate   = 100 * T_busy_core_us / elapsed_us       (aggregate core utilization; can exceed 100% when N > 1)
duty_avg         = 100 * T_busy_core_us / (N * elapsed_us)  (average per-core utilization; 0..100%)
parallel_cores   = T_busy_core_us / elapsed_us = duty_aggregate / 100
GOPS_busy        = logical_ops / (T_busy_core_us * 1e3)
GOPS_wall        = logical_ops / (elapsed_us * 1e3)
GOPS_wall        = GOPS_busy * parallel_cores
                 = GOPS_busy * (duty_avg / 100) * N
```

Consequences:

- If software reduces host work so wall time falls while `hw_cyc` stays constant, `GOPS_busy`, `mac_util`, and hardware execution time are unchanged, but `duty_aggregate`/`duty_avg` and `GOPS_wall` **rise**. Conversely, a software regression (extra CPU decode/validation, extra segments/syncs, serialized batch/async, adapter locks/copies) increases `elapsed_us` and lowers duty/`GOPS_wall` even with identical RTL and identical `hw_cyc`/`GOPS_busy`.
- If device-side segmentation/DDR traffic/on-chip fallback increases, `hw_cyc` and/or `stall_cycles` also increase; that changes both `GOPS_busy` and wall time.
- With multiple cores, aggregate duty measures total core utilization; `duty_avg` measures how fully the available `N` cores are used, and `parallel` shows achieved concurrency. Single-core jobs do not split across cores: to utilize `N` cores you need concurrent jobs/contexts/async/batch dispatch, balanced `preferred_core` selection, and enough queue depth.

### Inside `hw_cyc`: compute vs tile FSM vs stalls vs dispatch gaps

On the RTL path, active cycles reported by per-activation `PERF_CYCLES`/`batch_cycles` (and accumulated by the monotonic lifetime `TOTAL_BUSY_CYCLES_{LO,HI}` counters) include:

- PE/MAC issue cycles and tile FSM control/load/epilogue/drain cycles;
- DMA/weight/activation traffic wait cycles counted in `stall_cycles` (fetch stall, shared DMA backpressure, write drain);
- descriptor fetch/prefetch gaps, 2-cycle inter-tile gaps on back-to-back descriptors, `OP_SET_BASE`/`OP_NOP_FENCE` handling, and fence drain while active;
- optional sub-engine work (Spatial2D, transpose, NormReduce, DMA2D, Pointwise, W4 weight unpack) when descriptors target those blocks.

It does **not** include idle time before the ring starts, host-side descriptor packing, host/device queue idle gaps after the ring drains, boundary `BO_SYNC`/cache maintenance outside the active ring, CPU fallback layers, or host copies. `stall_cycles` counts only the stall subset defined by the RTL (`any_stall`); other active non-MAC cycles appear in `hw_cyc − stall_cycles` but are still not useful MAC operations.

### Multi-core / dual-Tile mapping

- A board may instantiate `N = num_cores` independent cores (`LiteNPUCore`, each with a `TileEngine` and `CommandRing`), e.g. a dual-Tile target with `--num-cores 2`. Each job executes on one selected core (`preferred_core` or scheduler load balancing); `hw_cyc` aggregated for concurrent jobs is the sum of each core's active cycles.
- If two cores run concurrently for the same wall interval, aggregate duty can approach `N × 100% = 200%`; `duty_avg` remains ≤100% and `parallel` approaches 2.
- Per-core job counts (`per_core_completed[]` / scheduler stats) reveal imbalance: identical total jobs on one core means the second core was idle (`parallel ≈ 1`, `duty_avg ≈ duty_aggregate / 2`), even though aggregate duty may look reasonable.
- **Clock/config identity:** `INFO_HW_INFO` is valid only when its ABI version field is `1`; `CLOCKS_VALID` gates the exported `INFO_NPU_CLK_HZ`/`INFO_SYS_CLK_HZ` (`litenpu_get_hw_info()` zeroes both clocks when clear; the mock backend also zeros the CSRs/caps), `CLOCK_DOMAIN_ASYNC` identifies independent `cd_npu`, and `CONFIG_ID_VALID` gates the exported deterministic 32-bit `INFO_HW_CONFIG_ID` CRC32 fingerprint (zero when clear). `litenpu_get_hw_info()` / `NPU_IOC_QUERY_HW_INFO` fail closed (`LITENPU_ERR_HW_CAPS_MISMATCH` / `LITENPU_ERR_BAD_ABI`) on partial or inconsistent per-core INFO, and report `info_flags=0`, clocks `0`, `hw_config_id=0` for legacy/zero INFO (old kernels lacking the ioctl fall back the same way). Use `litenpu_hw_info_t.cmdq_fifo_depth`/`max_ring_order`/`onchip_per_core_bytes`/`vram_bytes` for hardware geometry telemetry.
- **Lifetime vs per-activation counters:** `PERF_CYCLES`/`PERF_STALL_CYCLES` remain 32-bit per-activation counters (`batch_cycles`/`batch_stall_cycles`), resetting on each IDLE→ACTIVE activation/soft reset. Bitstreams advertising INFO ABI 1 + `MONOTONIC_TELEMETRY` expose 64-bit monotonic lifetime `TOTAL_BUSY_CYCLES_{LO,HI}` / `TOTAL_STALL_CYCLES_{LO,HI}` (reset only on hardware/clock-domain reset). The kernel driver validates INFO per core at probe (all valid and matching flags/clocks/config id with `MONOTONIC_TELEMETRY` set → monotonic totals; valid INFO without the flag or all-invalid INFO → legacy; partial/inconsistent → fail closed), initializes its baseline from raw `TOTAL_*` at probe so stats start at 0, samples raw 64-bit totals with hi-lo-hi retry (max 4 attempts), treats `raw < last` as a hardware hard reset (`delta = raw`), accumulates lifetime totals without resetting its baseline on `WPTR`/abort/soft-reset writes, and returns cumulative monotonic busy/stall values from `NPU_IOC_QUERY_STATS`, `NPU_IOC_QUERY_TELEMETRY`, and wait-fence `hw_cycles`/`stall_cycles`. Legacy bitstreams keep the existing 32-bit signed-reset delta heuristic unchanged. On non-kernel backends `litenpu_get_device_stats().total_hw_cycles` is still derived from current per-core `PERF_CYCLES` (latest ring execution); prefer per-call `litenpu_run_stats_t` deltas or kernel cumulative deltas for long runs.
- **Hot-path attribution (P1) and remaining limits:** Kernel telemetry replaces P0 query-time oldest-pending attribution with `npu_telemetry_sync_core()`, a per-core monotonic watermark advanced on the HW fence hot path: wait/poll iterations, HW-fence drain (credits only when the fence owner is still live; submit failure unwind suppresses credit), and closing-file release. The cumulative per-core busy sample is taken under `nd->irq_lock`; the watermark cursor (`nd->telemetry_attr_hw_cycles[]`) and client credit (`per_core_busy_cycles[]`) are updated under `nd->obj_lock` after sampling, so `irq_lock` and `obj_lock` are never nested. Each increasing sample credits the delta to the open non-closing file owning the oldest pending (not-done, lowest `job_id`) HW fence item on that core; with no owner or when credit is suppressed the cursor still advances (old cycles cannot be credited to a future client), while a non-increasing (equal or stale/concurrent) sample leaves the watermark unchanged and credits no cycles (never rewinds). Repeated submits, group fences, and sub/group waits share their owner/items and every cumulative delta is credited at most once (no double-credit across repeated waits/polls); closing-file release advances/discards only cores touched by the closing file while untouched cores keep other clients' in-flight attribution. `NPU_IOC_QUERY_TELEMETRY` and `NPU_IOC_QUERY_CLIENTS` are pure reads with respect to attribution (no `npu_telemetry_sync_core()` call, no cursor/client-counter mutation; `QUERY_TELEMETRY` still folds core cumulative hardware counters under `irq_lock`). Per-core client sums stay ≤ the core cumulative busy total. Legacy (`PERF_*` delta accumulation) and monotonic (`TOTAL_*`) paths both feed the same cumulative cursor. **Remaining limitation:** attribution is best-effort under same-core multi-client concurrency — observed deltas go to the oldest pending fence owner, and multi-client jobs that complete/drain without wait/poll observation (or overlap on one core) cannot be split exactly, so cycles can be discarded or attributed at the observation boundary; use per-core device utilization for reliable totals and per-process values as attribution estimates. `litenpu_monitor_query()`/`litenpu_monitor_query_clients()` keep TGID/open-fd aggregation and expose these cumulative values.

### Monitor utilization, clock, and PCIe interpretation (P1/P2)

- **Utilization and reset rules:** `litenpu_monitor` samples cumulative per-core busy cycles and computes per-core `busy_pct`, device `overall_util_pct` (mean of clamped per-core values, 0..100), and device `aggregate_util_pct` (sum of clamped per-core values, 0..`N×100`); JSON, TUI, and headless text clamp and print the same values. Sample 1 (or any sample after a baseline reset) is warmup: `utilization_valid:false`, zero rates/utilization, and no link-util percentages; static `pcie_link_capacity_bytes_per_s` remains available when link info is present. A baseline reset is triggered only by a real timebase/core-count change or cumulative counter decrease (`h2c_bytes`, `c2h_bytes`, submit/complete/fail jobs, per-core `busy_cycles`/`completed_jobs`); `reset_epoch` or `watchdog_resets` changes alone do not reset utilization/rates when the monotonic counters did not drop. Manual TUI `r` clears baselines and history.
- **`!clk`/`clock_warning` vs `npu_hz_estimated`/`(assumed)`:** `clock_warning` is a current-sample-only, non-sticky diagnostic computed after each delta update when raw utilization exceeds 100% (any core raw >100% or raw mean >100%); displayed `busy_pct`/overall/aggregate remain clamped and the warning clears on the next sample if raw values are in range. Separately, `npu_hz_estimated:true` / `(assumed)` / `npu_hz_source:"assumed"` marks the per-device 100 MHz fallback when that device has neither an explicit override (`--npu-hz` or valid `LITENPU_NPU_HZ`) nor a valid hardware-info clock (`litenpu_monitor_get_hw_info()`, `LITENPU_HW_INFO_FLAG_CLOCKS_VALID` set with `npu_clk_hz > 0`) — one-time per-device stderr warning at open; legacy/old kernels, old bitstreams, and local/mock backends without valid hardware-info clocks hit this fallback. An assumed clock alone never sets `!clk`. These are independent signals: a wrong clock scales rates/utilization and causes `!clk`. P2 `litenpu_monitor` automatically uses each device's `hw-info` clock (`npu_hz_source:"hw-info"`), with priority `--npu-hz` (`"cli"`) > valid `LITENPU_NPU_HZ` (`"env"`) > `hw-info` > `assumed`; `cli`/`env` are global overrides. JSON `schema_version: 2` remains unchanged and additive: per-device `npu_hz`/`npu_hz_estimated`/`npu_hz_source` are authoritative, while top-level `npu_hz`/`npu_hz_estimated` mirror the first device for compatibility.
- **Process utilization:** Per-process `util_pct` is the mean of clamped per-core percentages derived from each PID's cumulative `per_core_busy_cycles` deltas (P1 kernel watermark attribution, first-seen process reports zero utilization and stores raw counters as baseline); `per_core_busy_cycles` arrays are raw cumulative values. Because kernel attribution is best-effort under same-core concurrency/unobserved completion, process percentages are attribution estimates; compare their sum against device `aggregate_util_pct`/per-core busy to sanity-check coverage.
- **PCIe raw capacity and directional utilization:** Link capacity is computed per direction as `pci_link_speed_mts × 10^6 / 8 × pci_link_width` bytes/s (full-duplex raw line rate; no 8b/10b/128b/130b overhead deduction). `h2c_link_util_pct` and `c2h_link_util_pct` are each clamped 0..100, legacy `pcie_link_util_pct = max(h2c, c2h)`, and `pcie_bytes_per_s = h2c_bytes_per_s + c2h_bytes_per_s` is a combined byte rate, not a percentage basis. Non-PCI/unknown-link devices report `null` capacity/utilization fields. The TUI history buffers (`hist_h2c_rate`/`hist_c2h_rate`) feed separate fixed-scale H2C/C2H trend charts normalized to the same per-direction capacity. See `demo/app_common/monitor/README.md` for CLI/JSON/TUI details.

### Kinds of overhead and where they show up

| Effect | Primary evidence | Expected duty/GOPS signature |
|---|---|---|
| Host/runtime CPU work (plan decode/inspect, CRC, liveness, cache scans, lock contention) | host CPU-time profiling; plan/sync/CRC counters; gprof | Same `hw_cyc`, `GOPS_busy`; higher wall time; lower duty and `GOPS_wall`; device idle between submissions |
| Extra segments/jobs or graph create/destroy per inference | structural `pure_hw_single_seg`, jobs/segments; fake backend `graph_create/submit_graph/wait` | More submit/wait/fence calls, larger per-job overhead, more queue gaps; `hw_cyc` may also change if placement/per-segment overlap changes |
| Boundary sync / `mem_sync64` / `BO_SYNC` / cache maintenance | sync calls and bytes, exact-range vs full-BO; `flush` counts in bare-metal probe | No direct `hw_cyc` increase, but wall time and cache/D-cache overhead increase; duty/`GOPS_wall` fall |
| On-chip placement loss / DDR arena growth | compiler structural `onchip_bytes_used`, `arena_bytes`, activate traffic estimate; DDR stall cycles on board | Higher `hw_cyc`/`stall_cycles` and DDR traffic, lower `GOPS_busy` and wall throughput |
| Queue starvation / serialized batch/async / low queue depth | `peak_qdepth`, `active_jobs`, async depth/fallback, batch submission counts | Device idle between jobs; wall grows with unchanged `hw_cyc`; low duty; `parallel` < 1 or << N |
| Multi-core imbalance | per-core completed jobs, `balance`, `parallel` | Aggregate duty may hide idle cores; `duty_avg` low and `balance` low |
| CPU fallback layers / host staging / prepack | `cpu_fallback_layers`, `hw_layers`, prepack metadata, copy stats | CPU time included in wall but generates no device `hw_cyc`; can look like device idle if included in scope; conversely off-device prepack outside scope can hide host wall cost |
| Hardware compute/DMA efficiency (tile padding, small M/K, DW conv, DMA-bound) | `mac_util`, `logical_ops` vs `padded_ops`, `stall_pct`, roofline analysis | `hw_cyc` high with low `mac_util` (padding/stalls), or `stall_pct` high; duty may be high while useful throughput is low |

---

## 10. Illustrative Worked Interpretation (Hypothetical)

The numbers below are **hypothetical and illustrative only** (not a LiteNPU board measurement), to show how the formulas connect.

Suppose a single-core, 100 MHz NPU (`f_npu = 100e6`) runs a timed inference window with `hw_cyc = 2,000,000`, `elapsed_us = 40,000` (40 ms), and `logical_ops = 160,000,000` (160M ops):

```text
T_busy_core_us = 2,000,000 * 1e6 / 100e6 = 20,000 us (20 ms)
duty_avg = duty_aggregate = 100 * 20,000 / 40,000 = 50%
GOPS_busy = 160,000,000 / (20,000 * 1e3) = 8.0 GOPS
GOPS_wall = 8.0 * 0.50 = 4.0 GOPS
```

Now suppose a software-stack change leaves RTL, package mapping, and `hw_cyc` identical, but doubles per-inference runtime overhead so `elapsed_us = 80,000`:

```text
GOPS_busy = 8.0 GOPS (unchanged; same hw_cyc and work)
duty = 100 * 20,000 / 80,000 = 25%
GOPS_wall = 8.0 * 0.25 = 2.0 GOPS
```

That signature — unchanged `hw_cyc`/`GOPS_busy`, doubled wall time, halved duty and `GOPS_wall` — points to host/software/queue overhead rather than a compute-path or RTL change. Conversely, if `hw_cyc` rises while wall stays proportional, investigate placement/segmentation/DDR traffic or a different bitstream/geometry.

For a hypothetical dual-core target (`N = 2`) where both cores are concurrently active for 20 ms over a 40 ms wall window, `T_busy_core = 40 ms` of summed core time:

```text
duty_aggregate = 100 * 40 / 40 = 100%   (sum of core duty)
duty_avg       = 100 * 40 / (2 * 40) = 50%
parallel       = 40 / 40 = 1.0 active core on average
```

If both cores were busy for the entire 40 ms wall window, `duty_aggregate = 200%`, `duty_avg = 100%`, `parallel = 2.0`.

---

## 11. Measuring and Interpreting Duty on Hardware

### 11.1 Fair A/B setup (same RTL, board, and package contract)

- Use the **same bitstream** for both software branches when measuring software effects; if comparing compiler changes, compile each branch's model with its own compiler for the same ONNX/geometry/features/onchip and ensure the RTL/features/board match. Record bitstream checksum/build metadata, `csr.csv`/`hw_manifest.json` values, `num_cores`, `tile_*`, `simd_k`, `lanes_n`, `npu_clk_freq`, `onchip_arena_bytes`, and model package SHA-256.
- Load bitstreams into **volatile SRAM only** (`--load` / `openFPGALoader` / `deploy/pcie_reload.sh`). Do **not** write SPI flash unless the user explicitly requests it.
- Use canonical production URIs (`npu://` for Linux, `baremetal://` for bare-metal firmware). `mock://` is test-only and not a board measurement.
- Audit clock provenance: when `litenpu_hw_info_t.info_flags & LITENPU_HW_INFO_FLAG_CLOCKS_VALID` is set and `npu_clk_hz > 0` (and `sys_clk_hz > 0` for the system clock), use its `npu_clk_hz`/`sys_clk_hz` and record `hw_config_id` when `CONFIG_ID_VALID` is set. The library itself returns zero clocks and never guesses when INFO is legacy or invalid; consumers explicitly fall back and warn/log the source: `post_linux`, `demo_linux`, and `litenpu_demo_suite` use a valid `LITENPU_NPU_HZ` override first, else `litenpu_get_hw_info()`, else assume 100 MHz (or the build-time clock for bare-metal) with a warning; bare-metal `main.c` falls back to the `LITENPU_NPU_CLK_FREQ` build macro, then the synchronous system clock/100 MHz with a warning; `run_onnx.py` falls back to the offline `csr.csv`/manifest clock via legacy env only when runtime hardware-info clocks are unavailable; `litenpu_monitor` (P2b) uses `--npu-hz` > valid `LITENPU_NPU_HZ` > `litenpu_monitor_get_hw_info()` > assumed 100 MHz, exposed as JSON `npu_hz_source`. Prefer plain decimal integer Hz for `LITENPU_NPU_HZ` in A/B records (`run_onnx.py` normalizes valid overrides to integer Hz for the child C parser; C apps enforce their own finite/range checks). A wrong clock scales `busy_us`, `GOPS_busy`, duty, and monitor utilization.
- Compare same timing scope on both branches. In particular, check whether a branch's POST timer includes context lifecycle/verification or only submit/wait/run: current `demo/app_common/litenpu_demo_suite.c` documents `timing_scope=inference_only` (excludes load, context lifecycle, view binding, verification, stats), while older flows may differ. Do not compare a POST that includes setup/teardown against one that does not.
- Alternate branch runs and repeat (thermal/clock drift); record raw logs under `$LITENPU_BUILD_DIR`.

### 11.2 Bare-metal board measurements

Build from each branch with the same target/features/geometry:

```sh
source env.sh
export TARGET="${TARGET:?Set to the bare-metal target script}"
export UART_PORT="${UART_PORT:?Set to the serial device}"
export JTAG_CABLE="${JTAG_CABLE:?Set to the openFPGALoader cable name}"

./demo/baremetal/build.sh \
    --target "$TARGET" \
    --features FULL \
    --num-cores "${LITENPU_NUM_CORES:-1}" \
    --onchip-arena-kb 64 \
    --onnx <model.onnx> \
    --output-dir "$LITENPU_BUILD_DIR/demo_baremetal"
```

- For a production/service firmware run without the Phase 1 hardware POST self-test, pass `--without-post` (adds `-DDEMO_ENABLE_POST=0`); for POST + model self-test only, pass `--without-wb-feeder`. `DEMO_ENABLE_POST=0` is the compile-time gate in `demo/baremetal/main.c`.
- Load the bitstream to volatile SRAM and boot over UART, capturing the full log to a file under `$LITENPU_BUILD_DIR` (use `litex_term "$UART_PORT" --speed "${UART_BAUD:-115200}" --serial-boot --images ...`; do not use `--flash`).
- What to read from the log:
  - **Phase 1 POST (`litenpu_demo_run_all`)**: per-workload 0-ULP results, `PER_CORE_JOBS`, `RESULT: PASS`, `[LITENPU-POST] TELEMETRY ... logical_ops=... padded_ops=... hw_cyc=... stall_cyc=... elapsed_us=... logical=... padded=... busy=... duty=...% qdepth=...`, and `[NPU-PERF] GOPS_wall=... GOPS_busy=... duty=...% qdepth=... npu_hz=... npu_hz_src=...`. The POST `elapsed_us` covers only device inference execution (`litenpu_context_run` or concurrent submit + wait), not load/context/view setup/verification/stats; it sums hardware cycles/ops across all submitted jobs and cores.
  - **Phase 2 model self-test**: `[MODEL-SELFTEST] PASS (0-ULP) lat_us=... gops=...` for the compiled model (inference-only runner stats).
  - **Phase 3 external Wishbone batch loop**: `[WB-BATCH #...] batch=... lat_us=... wb_lat_cyc=... gops=... hw=... cpu_fb=...` and `[NPU-PERF] batch=... GOPS_wall=... GOPS_busy=... duty=...% qdepth=...`. Here `duty` is aggregate from `batch_stats.hw_cycles` vs `batch_stats.elapsed_us` (no division by `num_cores`); `wb_lat_cyc` is the RTL feeder's batch latency for cross-checking against wall time.
  - `per_core_completed[]`/scheduler stats show distribution across cores.

### 11.3 RISC-V Linux / PCIe host measurements

Build and stage a deployment bundle with the documented pipeline (see `docs/deployment_workflow.md`):

```sh
source env.sh
export TARGET="${TARGET:?Set to the Linux/PCIe target script}"

python3 deploy/build_hw.py \
    --target "$TARGET" \
    --features FULL \
    --output-dir "$LITENPU_BUILD_DIR/hw_board"

python3 deploy/bundle.py \
    --output-dir "$LITENPU_BUILD_DIR/bundle_board" \
    --hw-dir "$LITENPU_BUILD_DIR/hw_board" \
    --model <model.pkg.bin>

# Preflight: validate bundle manifest/artifacts, hardware caps, and golden outputs.
# Add --load --cable "$JTAG_CABLE" to program volatile SRAM before preflight.
python3 bench/run_hw_test.py \
    --bundle "$LITENPU_BUILD_DIR/bundle_board" \
    --uri npu:// \
    --out-json "$LITENPU_BUILD_DIR/bench/hw_preflight.json"
```

`bench/run_hw_test.py` performs bundle/artifact/capability validation and reconstructs expected outputs with `GoldenTileEmulator`; it is a preflight/golden metadata tool, not a substitute for runtime benchmark execution. Obtain on-device duty/throughput telemetry from the production binaries and device telemetry:

- **Linux PCIe host / RISC-V Linux demo** (`demo_riscv_linux`/`demo_pcie_linux`, built by `demo/pcie_linux/build.sh` or `demo/riscv_linux/build.sh`):

```sh
./build/demo_pcie_linux/demo_pcie_linux \
    --uri npu://0 \
    --pkg build/demo_pcie_linux/models/model.pkg.bin \
    --samples build/demo_pcie_linux/models/samples.bin \
    --zero-copy --batch 4 --iters 50 --warmup 5 --group-wait
```

  Outputs include `[RISCV-LINUX-DEMO] SUMMARY ... avg_lat_us measured=... GOPS`, `[NPU-PERF] dev=... cores=... tile=... pe=... f=...MHz clk_src=hw-info|env-override|fallback-100MHz feature=... mode=... batch=... jobs=... elapsed_us=... lat_us(p50,min,max)`, `per_core_jobs=[...] hw_cyc=... stall_cyc=... T_core_us=... T_span_us=...`, and `[NPU-PERF] GOPS_wall=... GOPS_busy=... GOPS_padded=... mac_util=... duty_avg=... parallel=... stall_pct=... overhead_us_per_job=... qdepth=... balance=... VERDICT=...`. Use `--async` to test pipelining, `--zero-copy` (default) vs `--user-buf` to isolate BO/staging effects, `--strict-hw` to reject CPU fallback, and `--no-irq` to compare interrupt vs poll wait.
- **Linux POST** (`post_linux`, built from `demo/app_common/post_linux/post_linux_main.c`):

```sh
./build/demo_pcie_linux/post_linux \
    --uri npu://0 \
    --post-dir build/demo_pcie_linux/post \
    --perf short --batch 4 --iters 20
```

  Emits `[POST-FUNC]`/`[POST-PERF]` functional 0-ULP checks and batched performance telemetry (`[POST-PERF] workload=... iters=... batch=... wall_us=... hw_cyc=... hw_layers=... cpu_fb=... max_ulp=...; [NPU-PERF] GOPS_wall=... GOPS_busy=... GOPS_padded=... mac_util=... duty_avg=... parallel=... stall_pct=... overhead_us_per_job=... qdepth=... balance=... npu_hz=... npu_hz_src=env-override|hw-info|fallback-100MHz RESULT=... VERDICT=...`). `duty_avg` here divides by `num_cores`; `parallel` is `T_busy_core/T_wall`. Optional `--multiprocess P` and `--test-kill9` exercise multi-process concurrency and cleanup (useful when diagnosing residency/queue behavior), not single-run duty.
- **Device/runtime telemetry and counters:** `litenpu_get_device_info()` (geometry, core count, feature mask, on-chip bytes), `litenpu_get_hw_info()` (176-byte `litenpu_hw_info_t`: `info_flags`, `sys_clk_hz`, `npu_clk_hz`, `hw_config_id`, `cmdq_fifo_depth`, `max_ring_order`, `onchip_per_core_bytes`, `vram_bytes`), `litenpu_monitor_get_hw_info()` (cached monitor copy), `litenpu_get_device_stats()` (`completed_jobs`, `failed_jobs`, `peak_qdepth`, per-core completed, kernel cumulative cycle fields), `litenpu_get_sched_stats()` (internal/static-link: `submitted_jobs`, `completed_jobs`, `irq_wakeups`, `peak_in_flight_descs`, `peak_active_jobs`, per-core stats, watchdog resets), and per-call `litenpu_run_stats_t` (`elapsed_us`, `hw_cycles`, `stall_cycles`, `logical_ops`, `padded_ops`, layers). Kernel UAPI counters expose ioctl/submit/wait/BO_SYNC activity; use `strace -c` or kernel-side instrumentation/counters on a scratch harness to count ioctl classes and bytes without modifying production code. `litenpu_diag --uri npu://0` checks capabilities/memory round-trip; `XADC`/sysfs hooks (where available) help correlate power/thermal state. Kernel per-core busy/stall counters are cumulative monotonic values (64-bit `TOTAL_*` total deltas when INFO advertises `MONOTONIC_TELEMETRY`; legacy 32-bit `PERF_*` accumulation otherwise); P1 hot-path attribution (`npu_telemetry_sync_core()` at wait/poll/drain/release) credits the oldest pending non-closing HW-fence owner once per delta, keeps `QUERY_TELEMETRY`/`QUERY_CLIENTS` pure reads, discards only touched cores on closing release, and remains best-effort for same-core multi-client overlap or unobserved completions. The `litenpu_monitor` CLI (version `1.1.0`, JSON `schema_version: 2`) reports device/process telemetry, mean `overall_util_pct` vs aggregate `aggregate_util_pct`, non-sticky current-sample `clock_warning` (`!clk`), raw per-direction PCIe link capacity/utilization, and (P2) automatic per-device clocks from `litenpu_monitor_get_hw_info()` (`npu_hz_source`: `cli|env|hw-info|assumed`; top-level clock fields mirror the first device); see `demo/app_common/monitor/README.md`.

### 11.4 `hw_cyc` normalized vs wall

- Convert cycles to time using the actual NPU clock: `busy_us = hw_cyc * 1e6 / f_npu_hz`. If `cd_npu`/`npu_clk_freq` differs from `sys_clk_freq`, use `npu_clk_freq` for `hw_cyc`; do not mix them.
- Compare per-inference or per-batch medians/averages across repeated runs; report `hw_cyc`, `stall_cyc`, `elapsed_us`, aggregate duty, `duty_avg`/`parallel`, `GOPS_busy`, `GOPS_wall`, per-core jobs, and qdepth together. A single number out of context is ambiguous: high duty with high stall% and low `mac_util` can be slower than lower duty with clean fast tiles; always state which metric is the target.
- Normalize A/B by reporting both absolute values and ratios (`exp/main`) for `hw_cyc`, wall/elapsed, duty, `GOPS_busy`, `GOPS_wall`, and deterministic operation counts. If `hw_cyc` changes, check whether RTL/geometry/bitstream or compiler placement changed; if only wall changes with the same `hw_cyc`, focus on software/queueing.

---

## 12. What Duty Cycle Does **Not** Mean

1. **Not logical array/tile utilization.** `duty = 100%` only says the device's active-cycle counter ran for the entire wall window. The PE array may be stalled on DMA (`stall_cycles`), waiting in tile FSM/load/epilogue phases, padding unused tile slots (`logical_ops < padded_ops`), or running sub-engines with different throughput. Use `mac_util`, `logical_ops` vs `padded_ops`, `stall_pct`, `GOPS_padded`/`GOPS_busy`, and structural/roofline analysis for useful compute efficiency.
2. **Not per-core normalized unless named `duty_avg`.** The `duty=` field in `litenpu_demo_suite.c`/bare-metal WB output is aggregate (`sum(hw_cyc)` across cores over wall time) and can exceed 100% on multi-core targets. `post_linux`/`demo_riscv_linux`'s `duty_avg` divides by `num_cores`; report which definition you are quoting. `parallel` shows actual concurrency separately. `litenpu_monitor` exposes both forms explicitly (`Overall(avg/core)`/`overall_util_pct` mean 0..100 vs `Aggregate(sum)`/`aggregate_util_pct` sum up to `N×100`, using clamped per-core percentages).
3. **Not a measure of software CPU overhead outside the timed scope.** Model load, package validation, context/session creation, view setup, output verification, stats aggregation, and cleanup are outside the inference-only POST/demo timer. Yet end-to-end application throughput still pays for them. Similarly, prepack/staging/copy work included inside a session call can reduce duty; work excluded from the timer can hide real wall cost. Always state the timing scope (start/end points) and report end-to-end latency/throughput alongside duty when evaluating deployment.
4. **Not a board result when computed by an emulator/model.** `GoldenTileEmulator.last_hw_cycles` is a tile-level emulated compute-cycle estimate (and `layer_hw_cycles` a per-layer split) covering emulated tile work, not hardware DMA stalls, sub-engine timing, queue gaps, or host overhead. `bench/runners/runner.py`'s emulator backend uses a first-order analytical cycle estimate (`padded_ops / 128`) for its `hw_cycles`/GOPS fields. `bench/profiler/roofline.py::theoretical_tile_fsm_breakdown` (including `zero_stall_pe_duty_pct` and `asymptotic_zero_stall_pe_duty_pct`) is a zero-stall ideal tile-FSM model. None of these is a measured RTL duty value; only `PERF_CYCLES`/`PERF_STALL_CYCLES` (per activation), monotonic `TOTAL_BUSY_CYCLES_{LO,HI}`/`TOTAL_STALL_CYCLES_{LO,HI}` (lifetime, when INFO advertises `MONOTONIC_TELEMETRY`), and device telemetry from a board run (or a faithful mock setup explicitly labeled as host/mock) produce measured duty numbers.
5. **Not proof of an RTL or hardware performance change.** Software stack regressions show up as low duty/`GOPS_wall` with unchanged `hw_cyc`/`GOPS_busy`; conversely, restoring on-chip placement or batching can lower wall time and raise duty without any RTL change. Check structural placement, segments/jobs, syncs, host CPU time, and `hw_cyc` before attributing a difference to hardware.
6. **Not a board claim unless measured.** Host/emulator/mock verification and tracked structural baselines do not constitute board sign-off; no board test is run or claimed in this cleanup. Reference to ignored historical reports does not make them tracked current claims.

---

## 13. Practical Checklist for Diagnosing Low Duty / Unexpected Throughput

Use this ordered checklist when `duty` or `GOPS_wall` is low or a branch regresses. Record each item with its raw value and timing scope.

| Step | Check | Commands / evidence | Interpretation |
|---:|---|---|---|
| 1 | **Validate scope and clock** | Confirm timed interval start/end, clock source (runtime `litenpu_get_hw_info()` / monitor per-device `litenpu_monitor_get_hw_info()`; `LITENPU_NPU_HZ` and monitor `--npu-hz` only as explicit global override/legacy fallback, with 100 MHz assumed fallback when hardware clocks are invalid/unavailable), `num_cores`, warmup/iters, `--batch`/`--async` mode; check `hw_layers > 0` and `cpu_fallback_layers == 0` for a hardware comparison (`--strict-hw`/`FALLBACK_DISABLED` where supported) | Wrong clock scales duty/GOPS/monitor utilization and can trigger non-sticky `!clk` (`clock_warning`); CPU fallback layers add wall time without `hw_cyc`; mismatched POST scope invalidates A/B |
| 2 | **Compare `hw_cyc` vs wall** | For each run: `T_busy_core_us`, `duty_aggregate`, `duty_avg`, `parallel`, `stall_pct`, `overhead_us_per_job`, per-core jobs/balance | Same `hw_cyc`, higher wall → host/software/queue overhead. Higher `hw_cyc` and stalls → device path/placement/traffic. Low `parallel`/balance → scheduling/queue starvation |
| 3 | **Count submissions, waits, syncs, and graphs** | Fake-backend counters / kernel UAPI/strace counts: `graph_create/destroy`, `submit_graph`, `submit_batch`, `wait/poll`, `mem_sync` calls/bytes, zero-size/full-BO syncs, `BO_SYNC` ranges; per-inference normalization | Warm `graph_create/destroy` should be 0 with handle cache; unexpected per-inference creates/destroys, extra waits, or full-BO syncs identify runtime/sync regressions |
| 4 | **Check segmentation and structural placement** | `test/profiling/structural.py` / `tools/capture_structural_baseline.py` on that branch's package: steps/segments, `pure_hw_single_seg`, CPU/hybrid layers, on-chip layers/bytes, `arena_bytes`, package/weight/metadata bytes, `prepack_kind` | More segments/jobs or lost on-chip placement increases host ops and DDR activation traffic; `pure_hw_single_seg=False` disables batch/async/direct fast paths; extra metadata/prepack explains load/copy cost |
| 5 | **Inspect batch/async queue depth and scheduling** | `peak_qdepth`, `active_jobs`, `peak_in_flight_descs`, `irq_wakeups`, `async_depth_used`/fallback, batch submit counts, `balance`, per-core completed | Low qdepth/serialized fallback means device idles between jobs; insufficient contexts/arena slots or non-pure plans prevent overlap; unbalanced `preferred_core` leaves cores idle |
| 6 | **Measure host CPU work and adapter glue** | Thread CPU-time per inference, gprof hotspots, compile-time counters (plan cache, sync cache, CRC calls), warm alloc/lock counts; adapter path minus direct path; RAW vs LOGICAL/FP32 delta | High host µs with low device work or low qdepth points to runtime/adapter overhead; extra plan/sync/CRC calls identify cache bypasses; lock/alloc regressions point to adapter or context pool issues |
| 7 | **Separate host staging/prepack/CPU fallback from device idle** | Use direct-BO/RAW paths vs host staging/LOGICAL; `litenpu_runner_get_io_copy_stats` in internal probes; compare `--zero-copy` vs `--user-buf`; inspect `prepack_kind` and copy-pass mirror | Time spent on host prepack/quant/layout or CPU fallback is not device idle and does not generate `hw_cyc`; conversely off-device work inside an end-to-end loop still caps application throughput |
| 8 | **Confirm with deterministic counters before/after a fix** | Warm allocations 0, cache-hit/miss counts, graph-cache reuse, exact sync budgets, structural fields, 0-ULP output checks | Deterministic gates prove the mechanism changed; timing then shows the duty/GOPS effect. Re-run only minimal affected tests and reuse unchanged evidence per test-economy rules |
| 9 | **Check hardware-side stalls and traffic** | `stall_pct`, `mac_util`, `logical_ops` vs `padded_ops`, on-chip usage/DDR traffic, clock/thermal state, kernel/device telemetry | High stall%/DDR traffic or low useful MAC fraction means device is active but inefficient (DDR-bound/padding/sub-engine); this is distinct from low duty (device idle) |

### Minimal diagnostic recipe

1. Capture one run's raw telemetry (`hw_cyc`, `stall_cyc`, `elapsed_us`, `logical_ops`, `padded_ops`, `per_core_jobs`, `qdepth`, `duty`, `GOPS_busy`, `GOPS_wall`, `hw_layers`, `cpu_fallback_layers`).
2. Recompute all definitions from Section 9 yourself (aggregate vs average duty, `parallel`, `GOPS_busy × parallel`) to catch scope/clock/definition mismatches.
3. Compare against the other branch with the same RTL/board/model/geometry/features/onchip and same timing scope.
4. Use the structural and counter steps (3–8 above) to identify whether the difference is host runtime cost, segmentation, sync/BO_SYNC, on-chip placement/DDR traffic, queue depth/balance, or hardware compute efficiency.
5. Archive raw logs and deterministic counters under `$LITENPU_BUILD_DIR`; report fresh vs reused evidence honestly, and do not claim board sign-off from host/mock or preflight tools.

---

## 14. Cross-References

- Overall architecture and build setup: `README.md`, `AGENTS.md`
- Verification tiers, harness, and test economy: `docs/verification_guide.md`, `test/README.md`
- Software API, stats structs, adapters, and kernel UAPI: `docs/api_software.md`
- Hardware features, CSR/CommandRing details, target integration: `docs/api_fpga.md`, `core/README.md`
- Deployment pipeline and bundle preflight: `docs/deployment_workflow.md`
- Static profiling helpers and structural analysis: `test/profiling/README.md`, `tools/capture_structural_baseline.py`
- Benchmark framework, model zoo, and analytical roofline: `bench/README.md`, `docs/performance_estimation.md`
- Demo build and board-run instructions: `demo/README.md`, `demo/baremetal/README.md`, `demo/riscv_linux/README.md`, `demo/pcie_linux/README.md`
- Monitor CLI/API, JSON schema v2, TUI layout, and interpretation limits: `demo/app_common/monitor/README.md`
- Driver/runtime sources and build: `driver/README.md`, `driver/Makefile`, `driver/sources.mk`
