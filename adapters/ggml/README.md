# LiteNPU External `llama.cpp` ggml Backend (`libggml-litenpu.so`)

`adapters/ggml/` builds an external dynamic `ggml` backend plugin (`libggml-litenpu.so`) for upstream `llama.cpp` with **zero modifications to upstream `llama.cpp` source** and **strict public-API-only coupling** (`#include "litenpu.h"`).

## Stage 1 Capabilities (WP4C)

- **Multi-NPU Device Enumeration & Instance Isolation (Zero Global Mutable State)**:
  - Enumerates target devices in priority order:
    1. `LITENPU_HW_URI` (comma-separated list, e.g., `npu://0,npu://1` or `mock://2,mock://2`)
    2. `LITENPU_DEVICE_URI` (comma-separated fallback)
    3. `litenpu_monitor_list_devices()` (automatic discovery of PCIe NPU devices as `npu://0..N-1`, up to 16 devices)
  - Registers independent `LiteNPU0`, `LiteNPU1`, ... devices (`GGML_BACKEND_DEVICE_TYPE_GPU`) and per-device `LiteNPU<i>` buffer types for native `llama.cpp -sm layer -ts ...` multi-card layer splitting and `--cpu-moe` hybrid MoE execution.
- **Dynamic VRAM & Chunked I/O (`256 MiB` -> `64 GiB+`)**:
  - Dynamically queries `litenpu_get_hw_info()`, `litenpu_get_device_info()`, and `litenpu_bo_alloc_caps()` per device (no hardcoded VRAM capacities).
  - Chunks all `litenpu_bo_write()` / `litenpu_bo_read()` transfers to `<= 256 MiB` per call.
- **Resident Boundary Policy**:
  - Keeps `token_embd` / `embed_tokens`, `output` / `lm_head` (unless `LITENPU_GGML_OFFLOAD_LM_HEAD=1`), and MoE router weights (`ffn_gate_inp`) on Host (`ggml-cpu`).
- **Supported `GGML_OP_MUL_MAT` Path**:
  - Claims 2D contiguous `GGML_OP_MUL_MAT` on `Q4_0`, `Q4_1`, `Q4_K`, `Q6_K`, and `Q8_0` weights (`src[1]` = `F32`, `dst` = `F32`). Rare/unquantized types (`F16`, `BF16`, `F32`, `IQ2_XXS`, etc.) and 3D/4D batched attention matmuls cleanly return `false` to `ggml-cpu`.
  - Repacks GGUF weights at load time (`set_tensor`) via `adapters/common/litenpu_w4_repack.{h,c}` with per-device N-sharding across `num_cores`.
  - Uses a per-device shape-keyed external-weight (`has_external_weights=1`) template cache across `M in {1, 4, 8, 16, 32, 64, 128, 256, 512}` via `litenpu_gemm_build_pkg()` and `litenpu_model_load_buffer_shared()` (1x VRAM weight BO shared across all tiers with automatic tier step-down on tight VRAM/plan bounds, zero-VRAM host-backed activations, and a shared `x_i8` input BO across shards), preferring `INT32` direct output with automatic `INT8` fallback on legacy bitstreams.
  - Submits multi-core shards concurrently via `litenpu_context_run_batch_ext()` over a persistent per-device worker pool.

## Stage 2 MoE Heterogeneous Engine (WP6B + WP6C)

- **Per-Device Host-Backed `LiteNPU<i>_MoE` BufferType**:
  - Each registered `LiteNPU<i>` owns an isolated Host-backed buffer type **`LiteNPU<i>_MoE`** (`is_host() == true`) and its own `litenpu_moe_cache_t*` slab cache (zero global mutable state), keeping native GGUF 3D expert tables in Host RAM without copying cold experts into VRAM.
  - Exposed through BOTH:
    1. A companion `GGML_BACKEND_DEVICE_TYPE_ACCEL` carrier device (`LiteNPU<i>_MoE`, `supports_op == false`) registered via `ggml_backend_device_register()` so upstream `llama.cpp` `-ot "exps=LiteNPU0_MoE"` resolves natively while `--cpu-moe` remains 100% on `ggml-cpu`.
    2. `ggml_backend_dev_get_extra_bufts` on `LiteNPU<i>` so automatic GPU weight placement picks `LiteNPU<i>_MoE` for 3D expert weights without overflowing VRAM.
- **`GGML_OP_MUL_MAT_ID` Heterogeneous Fast Paths**:
  - **`M = 1` Decode (`n_tokens == 1`)**: Looks up and atomically pins all `top_k` active experts via WP6A decayed-LFU (`litenpu_moe_cache_lookup_pin()`), caps NPU hits at `K_npu_cap` (`auto` / `additive` / `npu_first`), launches hit experts **`R`** in a single-fence `litenpu_context_run_batch_ext()` per core/shard using external-weight templates (`has_external_weights=1`, 0 extra weight VRAM), overlaps cold/overflow experts **`H`** concurrently on Host CPU, and writes outputs strictly in Router `k_idx` order. **0 bytes** of cold expert weights cross PCIe on the Decode hot path.
  - **`M > 1` Prefill (`n_tokens > 1`)**: Buckets `(tok_idx, k_idx)` by expert ID, enters temporary whole-card slab pooling (`litenpu_moe_cache_begin_prefill()`), splits active buckets concurrently across NPU (`M-tier` `litenpu_context_run_batch_ext()`) and CPU, and automatically falls back to 2-slot Ping-Pong Staging BO double-buffering (`litenpu_moe_cache_ping_pong_acquire()`) whenever a single layer exceeds card slab capacity.

## Build

```bash
source env.sh

# Build LiteNPU driver library (production or mock)
make -C driver OUT_DIR="${LITENPU_BUILD_DIR}/driver_prod" all

# Build libggml-litenpu.so against external llama.cpp checkout
make -C adapters/ggml \
    LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-${LITENPU_BUILD_DIR}/llama.cpp}" \
    DRIVER_DIR="${LITENPU_BUILD_DIR}/driver_prod" \
    OUT_DIR="${LITENPU_BUILD_DIR}/ggml_litenpu_prod"
```

CMake build:

```bash
cmake -S adapters/ggml -B "${LITENPU_BUILD_DIR}/ggml_litenpu_cmake" \
    -DLLAMA_CPP_DIR="${LLAMA_CPP_DIR:-${LITENPU_BUILD_DIR}/llama.cpp}" \
    -DLITENPU_DRIVER_DIR="${LITENPU_BUILD_DIR}/driver_prod"
cmake --build "${LITENPU_BUILD_DIR}/ggml_litenpu_cmake" -j
```

## Runtime Environment Variables

| Variable | Description |
|---|---|
| `GGML_BACKEND_PATH` | **Required by upstream `llama.cpp` dynamic loader**: path to `libggml-litenpu.so` (e.g. `${LITENPU_BUILD_DIR}/ggml_litenpu_prod/libggml-litenpu.so`) |
| `LITENPU_HW_URI` | Comma-separated device URIs (e.g. `npu://0`, `npu://0,npu://1`, or `mock://2,mock://2`) |
| `LITENPU_DEVICE_URI` | Fallback comma-separated device URIs when `LITENPU_HW_URI` is unset |
| `LITENPU_GGML_OFFLOAD_LM_HEAD` | Set to `1` to allow offloading `output.weight` / `lm_head` to `LiteNPU<i>` (default `0`, Host-pinned) |
| `LITENPU_MOE_SCHED_MODE` | Fiddler scheduler mode: `auto` (default), `additive` (NPU\|\|CPU bandwidth-balanced overlap), or `npu_first` (maximize NPU offload of cache hits) |
| `LITENPU_MOE_NPU_CAP` | Optional integer cap overriding `K_npu_cap` (max hit experts sent to NPU per token; `0` forces pure CPU) |
| `LITENPU_MOE_VRAM_BUDGET_MB` | Optional VRAM budget override in MiB for MoE slab cache capacity ablation (default: dynamic auto `min(85% free, 88% vram)`) |
| `LITENPU_MOE_BG_PROMOTE` | Enable (`1`, default) or disable (`0`) restrained background expert promotion during Decode |
| `LITENPU_MOE_PROMOTE_INTERVAL` | Minimum decode tokens between background promotions (`0` disables throttle; default `4`) |
| `LITENPU_MOE_CPU_THREADS` | Worker threads used for concurrent Host CPU cold/overflow experts (default `min(hw_threads, 8)`) |
| `LITENPU_MOE_STATS` | Set to `1` to print per-device MoE cache hit/VRAM/PCIe telemetry to `stderr` on teardown |

## Usage with `llama.cpp`

### Stage 1 / Stage 4 (`--cpu-moe` baseline)

```bash
LD_LIBRARY_PATH="${LITENPU_BUILD_DIR}/driver_prod:${LITENPU_BUILD_DIR}/ggml_litenpu_prod:${LLAMA_CPP_DIR}/build/bin" \
GGML_BACKEND_PATH="${LITENPU_BUILD_DIR}/ggml_litenpu_prod/libggml-litenpu.so" \
LITENPU_HW_URI="npu://0" \
"${LLAMA_CPP_DIR}/build/bin/llama-cli" -m model.gguf -ngl 99 --fit off -nkvo --cpu-moe -p "Hello"
```

### Stage 2 / Stage 6 Single-Card Dynamic Slab MoE (`-ot "exps=LiteNPU0_MoE"`)

```bash
LD_LIBRARY_PATH="${LITENPU_BUILD_DIR}/driver_prod:${LITENPU_BUILD_DIR}/ggml_litenpu_prod:${LLAMA_CPP_DIR}/build/bin" \
GGML_BACKEND_PATH="${LITENPU_BUILD_DIR}/ggml_litenpu_prod/libggml-litenpu.so" \
LITENPU_HW_URI="npu://0" \
LITENPU_MOE_SCHED_MODE="additive" \
LITENPU_MOE_STATS="1" \
"${LLAMA_CPP_DIR}/build/bin/llama-cli" -m moe_model.gguf -ngl 99 --fit off -nkvo \
    -ot "exps=LiteNPU0_MoE" -p "Explain Mixture-of-Experts."
```

### Stage 2 / Stage 6 Multi-Card Layer-Split (`-sm layer -ts ...`)

```bash
LD_LIBRARY_PATH="${LITENPU_BUILD_DIR}/driver_prod:${LITENPU_BUILD_DIR}/ggml_litenpu_prod:${LLAMA_CPP_DIR}/build/bin" \
GGML_BACKEND_PATH="${LITENPU_BUILD_DIR}/ggml_litenpu_prod/libggml-litenpu.so" \
LITENPU_HW_URI="npu://0,npu://1" \
LITENPU_MOE_SCHED_MODE="auto" \
"${LLAMA_CPP_DIR}/build/bin/llama-cli" -m moe_model.gguf -ngl 99 --fit off -nkvo -sm layer -ts 1,1 \
    -ot "blk\.([0-9]|1[0-6])\.ffn_.*_exps=LiteNPU0_MoE" \
    -ot "blk\.(1[7-9]|2[0-9]|3[0-1])\.ffn_.*_exps=LiteNPU1_MoE" \
    -p "Hello"
```

### Reproducible MoE Benchmark Driver (`bench/bench_llamacpp_moe.py`)

```bash
source env.sh

# Synthetic 4-way ablation on live FPGA (ggml-cpu vs --cpu-moe vs additive vs npu_first)
python3 bench/bench_llamacpp_moe.py --mode synthetic --uri npu://

# End-to-end GGUF benchmark via llama-bench
python3 bench/bench_llamacpp_moe.py --mode gguf --model moe_model.gguf --uri npu://
```
