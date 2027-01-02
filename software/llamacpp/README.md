# LiteNPU `llama.cpp` Thin Orchestration Package (`software/llamacpp/`)

Pure Python standard-library wrappers for running upstream `llama.cpp`
(`llama-cli`, `llama-completion`, and `llama-server`) with the external
`libggml-litenpu.so` ggml backend plugin (`adapters/ggml/`).

Key design properties:
- **Zero third-party Python dependencies**: pure stdlib only (no imports from
  `software/llm/`, `numpy`, `onnx`, `onnxruntime`, `fastapi`, or `uvicorn`).
- **Dynamic hardware & VRAM discovery**: queries live device topology and
  memory capacity via `liblitenpu.so` monitor APIs (`litenpu_monitor_*`), with
  no hardcoded VRAM limits.
- **Fast GGUF header inspection**: reads GGUF v2/v3 KV metadata directly to
  auto-detect Dense vs. MoE models and extract layer counts without reading
  tensor payloads.
- **Single-card & multi-card placement**: automatically emits `-sm layer -ts ...`
  and contiguous per-card MoE override regexes (`-ot blk\.(...).ffn_.*_exps=LiteNPU<i>_MoE`)
  scaled dynamically to each card's VRAM.

## Quick Examples

### 1. Dense Model Chat / Prompt

```bash
# Single-turn prompt (auto-discovers NPU device & binaries)
python3 software/llamacpp/chat.py -m path/to/dense.gguf -p "Explain what an FPGA is." -n 128

# Interactive chat (omit -p)
python3 software/llamacpp/chat.py -m path/to/dense.gguf --system "Be concise."

# Module invocation also works without PYTHONPATH when installed editable
python3 -m litenpu.software.llamacpp.chat -m path/to/dense.gguf -p "Hello" --dry-run
```

### 2. Single-Card MoE Modes (`auto`, `cache`, `cpu-moe`, `none`)

```bash
# Auto mode: enables LiteNPU0_MoE dynamic slab cache when GGUF expert_count > 1
python3 software/llamacpp/chat.py -m path/to/moe.gguf -p "Summarize MoE routing."

# Explicit cache mode with additive NPU||CPU overlap and teardown telemetry
python3 software/llamacpp/chat.py -m path/to/moe.gguf \
    --moe-mode cache \
    --moe-sched-mode additive \
    --moe-stats \
    -p "Hello"

# Baseline host-only expert placement (--cpu-moe)
python3 software/llamacpp/chat.py -m path/to/moe.gguf --moe-mode cpu-moe -p "Hello"
```

### 3. Multi-Card Layer Split (`--multi-npu layer`)

```bash
# Dynamic VRAM-proportional split across multiple NPU cards
python3 software/llamacpp/chat.py -m path/to/moe.gguf \
    --uri npu://0,npu://1 \
    --multi-npu layer \
    --moe-mode cache \
    -p "Hello"

# Explicit split ratio override (e.g. asymmetric cards)
python3 software/llamacpp/chat.py -m path/to/moe.gguf \
    --uri npu://0,npu://1 \
    --multi-npu layer \
    --tensor-split 1,4 \
    --dry-run
```

### 4. OpenAI-Compatible Server (`serve.py`)

```bash
# Start llama-server on port 8000 with auto MoE detection
python3 software/llamacpp/serve.py -m path/to/model.gguf \
    --host 0.0.0.0 --port 8000 --alias litenpu-llm -c 4096 -np 1

# Multi-card MoE server with API key and Jinja chat templates
python3 software/llamacpp/serve.py -m path/to/moe.gguf \
    --uri npu://0,npu://1 --api-key my-token --jinja --moe-stats
```

### 5. Dry-Run Inspection, `--fit`, & Pass-Through Arguments

Use `--dry-run` to inspect the resolved binary, devices, GGUF metadata,
environment variables (including `GGML_BACKEND_PATH`, which upstream
`ggml_backend_load_all()` requires to load `libggml-litenpu.so`), and
copy-pasteable command without launching:

```bash
python3 software/llamacpp/chat.py -m path/to/model.gguf --uri mock://2 --dry-run

# Opt into upstream auto-fit on high-VRAM cards (default is --fit off because
# upstream --fit-target (-fitt) defaults to a 1024 MiB margin that drops layers on 256 MiB-2 GiB cards)
python3 software/llamacpp/chat.py -m path/to/model.gguf --fit on --dry-run

# Pass arbitrary extra flags verbatim to llama.cpp after `--`
python3 software/llamacpp/chat.py -m path/to/model.gguf -p "Hi" -- --seed 42 --flash-attn on
```

## Environment Variables

| Variable | Purpose |
|---|---|
| `LITENPU_BUILD_DIR` | Build root (defaults to `<repo_root>/build`) |
| `LLAMA_CPP_DIR` | Path to upstream `llama.cpp` checkout (default: `<build_dir>/llama.cpp`) |
| `LITENPU_GGML_PLUGIN_DIR` | Directory containing `libggml-litenpu.so` |
| `GGML_BACKEND_PATH` | Automatically set by the launcher to `<plugin_dir>/libggml-litenpu.so` so upstream `llama.cpp` loads the out-of-tree plugin |
| `LITENPU_DRIVER_DIR` | Directory containing `liblitenpu.so` |
| `LITENPU_HW_URI` | Comma-separated target device URIs (`npu://0`, `npu://0,npu://1`, `mock://2`) |
| `LITENPU_DEVICE_URI` | Fallback comma-separated target device URIs when `LITENPU_HW_URI` is unset |
| `LITENPU_MOE_SCHED_MODE` | MoE scheduler policy (`auto`, `additive`, `npu_first`) |
| `LITENPU_MOE_NPU_CAP` | Optional cap on hit experts routed to NPU per decode token |
| `LITENPU_MOE_VRAM_BUDGET_MB` | Optional MoE slab cache VRAM budget override in MiB |
| `LITENPU_MOE_BG_PROMOTE` | Enable (`1`) or disable (`0`) background expert promotion |
| `LITENPU_MOE_PROMOTE_INTERVAL` | Minimum decode tokens between background promotions |
| `LITENPU_MOE_CPU_THREADS` | Worker threads for concurrent host CPU expert execution |
| `LITENPU_MOE_STATS` | Set to `1` to emit MoE cache/PCIe telemetry on teardown |
| `LITENPU_GGML_OFFLOAD_LM_HEAD` | Set to `1` to allow offloading `output`/`lm_head` to LiteNPU |
