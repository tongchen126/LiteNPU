# LiteNPU Userspace LLM Toolchain, Multi-Turn Chat & OpenAI Server Guide (`software/llm/`)

This directory contains the zero-PyTorch **userspace W4A8 LLM toolchain, unified single/multi-turn CLI, and OpenAI-compatible HTTP/SSE server** layered cleanly on top of LiteNPU's ONNX Runtime adapters (`adapters/onnxruntime/litenpu_ort_custom_op.c` -> `liblitenpu_ort.so`, op `com.litenpu::LiteNPUSubgraph`, and `liblitenpu_ort_ep.so` `LiteNPUExecutionProvider`) and declarative multi-tile parallelism policy (`spec/parallel_policy.json` -> `adapters/parallel_policy.py`). It supports pretrained models from **135M to 1B+** on live FPGA PCIe hardware (`RK-XCKU5P`, 2 cores @ 200 MHz, 2 GiB VRAM) and scales cleanly to **3B–7B+** when hardware VRAM grows (e.g., 16 GiB).

---

## 1. Modular Architecture & Dependency DAG

`software/llm/` is organized as five layered subpackages enforcing a **strict acyclic DAG**:

```text
common/  ──▶  model/   ──▶  backend/  ──▶  frontend/
   └───────▶  export/  (lazily emits genai_config via backend/genai.py)
```

- **Strict import direction**: lower layers never import upper layers, `backend/ort.py` and `backend/genai.py` have **zero cross-imports**, `export/` never imports `frontend/`, and no module under `software/llm/` imports `targets/`.
- **Lazy optional dependencies**: importing `litenpu.software.llm`, `common`, `model`, `export`, `backend`, or `frontend` (and querying registries such as `list_exporters()`, `list_backends()`, `list_model_adapters()`, `list_frontends()`) never eagerly imports `hf_exporter`, `onnx_exporter`, `onnxruntime`, `onnxruntime_genai`, `cv2`, `fastapi`, or `uvicorn`. Heavy runtimes and exporters are loaded on demand only when the selected exporter, backend, vision path, or HTTP server is invoked.
- **Zero-copy public-ABI NPU execution**: `adapters/` depends strictly on public `driver/include/litenpu.h` (including `litenpu_run_parallel_group()`) and `adapters/common/litenpu_adapter_io.h`, sharing one process-wide refcounted `litenpu_device_t` and `1x` weight/epilogue BOs across `{M=1, M=32}` (or `--prefill-m-tiers`) siblings via `litenpu_model_load_buffer_shared()`.

### Directory & Component Overview

| Path | Layer | Role |
|---|---|---|
| `software/llm/__init__.py` | Package root | PEP 562 lazy exports of `common`, `model`, `export`, `backend`, `frontend` |
| `software/llm/__main__.py` | Package CLI | `python3 -m litenpu.software.llm [export\|chat\|serve] ...` dispatcher (`run` alias also supported; `export` and `serve` lazily imported only on subcommand) |
| `software/llm/export_llm.py` | Exporter CLI | Thin launcher for the unified SafeTensors (`--from-hf`) / pre-exported ONNX (`--from-onnx`) W4A8 bundle exporter (`--parallel-profile auto\|serial\|llm_decoder`) |
| `software/llm/chat_llm.py` | Unified CLI | Thin launcher for single-turn inference and multi-turn chat (`--backend ort\|genai`) |
| `software/llm/serve_llm.py` | HTTP Server CLI | Thin launcher for the OpenAI-compatible FastAPI + Uvicorn HTTP/SSE server |
| `software/llm/export/base.py` | `export` (contract) | `BaseLlmExporter`, `ExporterSpec`, `LlmExportOptions`, shared EPContext / `genai_config.json` / manifest helpers |
| `software/llm/export/registry.py` | `export` (lazy) | `@register_exporter`, `list_exporters`, `get_exporter_spec`, `get_exporter_class`, `create_exporter`, `unregister_exporter` |
| `software/llm/export/hf_exporter.py` | `export` (lazy `numpy`/`onnx`) | `HfSafetensorsExporter` (`hf`): pure-NumPy SafeTensors -> LiteNPU W4A8 stateful ONNX bundle exporter (zero `torch`/ORT dependency) |
| `software/llm/export/onnx_exporter.py` | `export` (lazy `onnx`/`onnxruntime`) | `OnnxRewriteExporter` (`onnx`): pre-exported ONNX LLM -> LiteNPU W4A8 bundle rewriter/compiler (preserves fused ORT kernels, GDN state, and vision sidecars) |
| `software/llm/export/cli.py` | `export` (CLI) | Unified `export_llm` argument parser (`--from-hf` / `--from-onnx`), Hub download helpers, and lazy exporter dispatch |
| `software/llm/common/streaming.py` | `common` (stdlib leaf) | `ThinkingStreamFilter`, `<think>` split, stop-string holdback, UTF-8 safe delta helpers |
| `software/llm/common/telemetry.py` | `common` (stdlib leaf) | Public C ABI telemetry probes, HW fingerprint, plugin auto-resolution, portable path sanitization |
| `software/llm/common/tokenizer.py` | `common` (lazy `tokenizers`) | HuggingFace Rust tokenizer loader, EOS resolution, UTF-8 stream decode helpers |
| `software/llm/common/sampling.py` | `common` (`numpy`) | Bit-exact greedy fastpath, repetition penalty, top-k, and top-p nucleus sampling |
| `software/llm/common/quant_compile.py` | `common` (`numpy`/`onnx`) | W4/INT8 weight quantization, tile-N-aligned sharding (`plan_llm_w4_island_shards`), M-tier v6 `.pkg.bin` compilation, portable `genai_config.json`, 0-ULP parity check |
| `software/llm/model/config.py` | `model` | `LlmModelConfig`, `ModelCapabilities`, `detect_model_capabilities`, hybrid-GDN & GenAI type normalization |
| `software/llm/model/base.py` | `model` | `BaseModelAdapter`, `BaseVisionAdapter`, `TemplateSpec`, `EffortSupport`, shared chat/thinking helpers |
| `software/llm/model/registry.py` | `model` | `@register_model_adapter`, `detect_model_adapter`, `list_model_adapters`, `create_model_adapter` |
| `software/llm/model/qwen.py` | `model` | `Qwen25ModelAdapter` (`qwen2.5`), `Qwen3ModelAdapter` (`qwen3`), `Qwen35ModelAdapter` (`qwen3.5`, paired with `Qwen35VisionAdapter`) |
| `software/llm/model/qwen35_vision.py` | `model` (lazy `cv2`/`onnxruntime`) | `Qwen35VisionAdapter` & `Qwen35VisionEncoder` (`smart_resize`, patchify, lazy CPU vision encoder, placeholder expansion, 3D MRoPE, embedding merge) |
| `software/llm/model/gemma.py` | `model` | `GemmaModelAdapter` (`gemma`) |
| `software/llm/model/llama_mistral.py` | `model` | `Llama3ModelAdapter` (`llama3`), `MistralModelAdapter` (`mistral`), `ZephyrModelAdapter` (`zephyr`) |
| `software/llm/model/deepseek.py` | `model` | `DeepSeekModelAdapter` (`deepseek`) |
| `software/llm/model/generic.py` | `model` | `PlainModelAdapter` (`plain`) |
| `software/llm/backend/base.py` | `backend` (stdlib) | `BaseLlmRunner`, `BaseMultiTurnBackend`, `BackendSpec`, `ChatImageRecord`, `OrtExecutionOptions` |
| `software/llm/backend/registry.py` | `backend` (lazy) | `@register_backend`, `list_backends`, `get_backend_spec`, `create_runner`, `create_multiturn_backend` |
| `software/llm/backend/ort.py` | `backend` (lazy `onnxruntime`) | `LitenpuOrtRunner`, `OrtMultiTurnBackend`, `OrtKvSlotState` (CustomOp & Plugin EP, hybrid GDN, 3D MRoPE vision, host-RAM KV slot export/import) |
| `software/llm/backend/genai.py` | `backend` (lazy `onnxruntime_genai`) | `LitenpuGenaiRunner`, `GenaiMultiTurnBackend` (C++ `og.Generator` loop & KV cache; zero `onnxruntime` import) |
| `software/llm/frontend/base.py` | `frontend` (stdlib) | `BaseLlmFrontend`, `FrontendSpec` |
| `software/llm/frontend/registry.py` | `frontend` (lazy) | `@register_frontend`, `list_frontends`, `create_frontend` |
| `software/llm/frontend/chat_session.py` | `frontend` | Engine-neutral `ChatConfig`, `ChatTurnRecord`, `ChatSession`, slash commands, REPL loop |
| `software/llm/frontend/cli.py` | `frontend` | `CliLlmFrontend` powering `chat_llm.py` (`--mode auto\|run\|chat`, `--inspect-only`) |
| `software/llm/frontend/kv_cache_pool.py` | `frontend` (stdlib) | Thread-safe `HostLruKvCachePool` for multi-slot LCP KV/state prefix reuse |
| `software/llm/frontend/openai_server.py` | `frontend` (lazy `fastapi`/`uvicorn`) | `OpenAIServerFrontend`, `OpenAIServerConfig`, `OpenAIServerService`, FastAPI routes & SSE streamer |

### Multi-Tile Parallelism & Dual-Core LLM Execution

- **Declarative Policy (`spec/parallel_policy.json`)**: Controls all 5 multi-core execution modes (`MULTI_STREAM`, `BATCH_SPLIT`, `ROW_STRIP`, `DAG_BRANCH`, `TENSOR_SHARD`) across `serial`, `cnn_vision`, `vit_encoder`, `mlp_dense`, and `llm_decoder` profiles.
- **1-Homogeneous Per-Token Dynamic `W4A8` Dual-Core Graph**: Keeps low-FLOP control/nonlinearities (`RMSNorm`, `RoPE`, `GQA SDPA`, `KV-Cache`, `SwiGLU`, FP32 residual `Add` — `<0.2%` of FLOPs) in standard ONNX ops on host ORT while offloading decoder linear projections (~99.8% of MACs, **0 CPU fallback steps**) to `W4A8 MatMulNBits` islands.
- Under `--parallel-profile llm_decoder` (auto-selected on multi-core bitstreams):
  - `gate_proj` + `up_proj` split cleanly across cores (`OUT_MAP_WHOLE` zero-copy on both Prefill and Decode).
  - `qkv`, `o_proj`, and `down_proj` slice prepacked 4-bit weights `(B, scales, zp)` along `N` at `hw_cfg.tile_n` boundaries with zero re-quantization loss, maintaining **1.0x total VRAM** and **0-ULP bit-exact parity** vs single-core `serial`.

---

## 2. Dependencies & Building the ORT Plugin

### Python Dependencies

- **Core (export / rewrite / pure-ORT runner & chat)**: `numpy`, `onnx`, `onnxruntime`, `tokenizers` (HuggingFace Rust tokenizer; zero PyTorch required).
- **Optional — Vision input (Qwen3.5 `--image` / `image_url`)**: `opencv-python` (`cv2`).
- **Optional — GenAI backend (`--backend genai`)**: `onnxruntime-genai` matching your `onnxruntime` version.
- **Optional — OpenAI HTTP server (`serve_llm.py`)**: install the `[serve]` extra (`fastapi>=0.100`, `uvicorn>=0.23`, `pydantic>=2.0`):

```bash
pip install -e ".[serve]"
# or directly:
pip install "fastapi>=0.100" "uvicorn>=0.23" "pydantic>=2.0"
```

### Build the Native Driver & ORT Adapter Libraries

```bash
# Production PCIe FPGA build (liblitenpu.so + liblitenpu_ort.so)
make -C driver OUT_DIR=build/demo_pcie_xcku5p_16_2_FULL_200M all ort_plugin

# Host-only mock build (mock://2)
make -C driver OUT_DIR=build/driver_mock LITENPU_ENABLE_MOCK_BACKEND=1 all ort_plugin
```

---

## 3. `Qwen3.5-0.8B` End-to-End Quickstart

Copy-pasteable workflow matching `export_llm.py --help`, `chat_llm.py --help`, and `serve_llm.py --help` (using portable relative `build/...` paths).

> **Hardware Requirement (`LOWBIT`)**: All W4A8 LLM exports (`--from-hf` and `--from-onnx`) require a `LOWBIT`-enabled `--hw-dir` (`--features FULL` or `...+LOWBIT`, supporting `INT4`/`UINT4` weights). Non-`LOWBIT` targets such as bare `VIT` or `CNN` are rejected upfront before downloading or calibrating.
>
> **Choosing `--from-hf` vs `--from-onnx` for `Qwen3.5`**: `--from-hf Qwen/Qwen3.5-0.8B` natively exports the `Qwen3.5` hybrid Gated DeltaNet text decoder directly from SafeTensors (`model.language_model.*`, OffsetRMSNorm, gated full attention, partial 3D MRoPE). For **multimodal image input** (`vision_encoder.onnx`), use `--from-onnx onnx-community/Qwen3.5-0.8B-ONNX`.

```bash
# 1a) Export Qwen3.5-0.8B from pre-exported ONNX repo (recommended when multimodal vision_encoder.onnx is needed)
python3 software/llm/export_llm.py \
  --from-onnx onnx-community/Qwen3.5-0.8B-ONNX \
  --onnx-subpath onnx/model_q4f16.onnx \
  --hw-dir build/demo_pcie_xcku5p_16_2_FULL_200M \
  --out-dir build/llm_models/qwen35_0.8b_bundle \
  --block-size 128 --prefill-m-tiers 8,16,32 \
  --parallel-profile llm_decoder --workers 4

# 1b) Or export Qwen3.5-0.8B text decoder natively from HuggingFace / ModelScope SafeTensors
python3 software/llm/export_llm.py \
  --from-hf Qwen/Qwen3.5-0.8B \
  --hw-dir build/demo_pcie_xcku5p_16_2_FULL_200M \
  --out-dir build/llm_models/qwen35_0.8b_hf_bundle \
  --block-size 128 --prefill-m 32 --workers 4

# 2a) Interactive multi-turn chat on FPGA (pure-ORT backend)
python3 software/llm/chat_llm.py \
  --backend ort \
  --bundle-dir build/llm_models/qwen35_0.8b_bundle \
  --plugin build/live_hw_driver/liblitenpu_ort.so \
  --uri npu:// \
  --max-new-tokens 256 --temperature 0.7

# 2b) Single-turn greedy prompt
python3 software/llm/chat_llm.py \
  --backend ort \
  --bundle-dir build/llm_models/qwen35_0.8b_bundle \
  --plugin build/live_hw_driver/liblitenpu_ort.so \
  --uri npu:// \
  --temperature 0 --max-new-tokens 128 \
  --prompt "Explain what an FPGA is in two sentences."

# 2c) Multimodal image input (vision bundle)
python3 software/llm/chat_llm.py \
  --backend ort \
  --bundle-dir build/llm_models/qwen35_0.8b_bundle \
  --plugin build/live_hw_driver/liblitenpu_ort.so \
  --uri npu:// \
  --image path/to/image.png \
  --prompt "Describe what is in this image."

# 3a) Launch OpenAI-compatible HTTP/SSE server (8-slot host-RAM LRU KV cache)
python3 software/llm/serve_llm.py \
  --backend ort \
  --bundle-dir build/llm_models/qwen35_0.8b_bundle \
  --plugin build/live_hw_driver/liblitenpu_ort.so \
  --uri npu:// \
  --host 0.0.0.0 --port 8000 \
  --model-id Qwen3.5-0.8B \
  --max-kv-slots 8

# 3b) Stream a chat completion via curl
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen3.5-0.8B","user":"alice","stream":true,"temperature":0,"max_tokens":128,"messages":[{"role":"user","content":"Explain what an FPGA is in two sentences."}]}'
```

---

## 4. Export / Rewrite & Dual-Core Compile (`export_llm.py`)

A single unified CLI (`software/llm/export_llm.py`, also reachable via `python3 -m litenpu.software.llm export`) handles both SafeTensors sources (`--from-hf`, backed by `HfSafetensorsExporter`) and pre-exported ONNX LLM sources (`--from-onnx`, backed by `OnnxRewriteExporter`).

- **`--hw-dir` `LOWBIT` Requirement**: W4A8 LLM export requires a `LOWBIT`-enabled hardware build (`--features FULL` or `...+LOWBIT`, exposing `INT4`/`UINT4` in `supported_dtypes`). Non-`LOWBIT` targets (e.g., bare `VIT` or `CNN`) fail fast with a `LOWBIT` error before any Hub download or calibration begins.

### From HuggingFace / ModelScope SafeTensors (`--from-hf`)

`export_llm.py --from-hf` natively supports both:
- Standard KV-only decoders (`Llama`, `Qwen2/2.5`, `Qwen3`, `Mistral`), and
- `Qwen3.5` hybrid Gated DeltaNet text decoders (`model.language_model.*` SafeTensors prefix, OffsetRMSNorm `(1+w)`, gated full attention with `q_norm`/`k_norm`, and partial 3D MRoPE).

For multimodal image input (`vision_encoder.onnx`), use `--from-onnx onnx-community/Qwen3.5-0.8B-ONNX`. Architectures with unsupported SafeTensors host ops (e.g., MoE, Gemma softcapping/sliding window) are rejected upfront with a message recommending `--from-onnx`.

```bash
# Export Qwen3.5-0.8B text decoder natively from SafeTensors (repo ID or local dir)
python3 software/llm/export_llm.py \
  --from-hf Qwen/Qwen3.5-0.8B \
  --hw-dir build/demo_pcie_xcku5p_16_2_FULL_200M \
  --out-dir build/llm_models/qwen35_0.8b_hf_bundle \
  --block-size 128 --prefill-m 32 --workers 4

# Or via the package module entrypoint
python3 -m litenpu.software.llm export \
  --from-hf Qwen/Qwen2.5-0.5B-Instruct \
  --hw-dir build/demo_pcie_xcku5p_16_2_FULL_200M \
  --parallel-profile auto \
  --prefill-m 32 --workers 4
```

### From Pre-Exported ONNX LLMs (`--from-onnx`)

```bash
# Export directly from a Hub ONNX repo (recommended for Qwen3.5-0.8B multimodal/GDN)
python3 software/llm/export_llm.py \
  --from-onnx onnx-community/Qwen3.5-0.8B-ONNX \
  --onnx-subpath onnx/model_q4f16.onnx \
  --hw-dir build/demo_pcie_xcku5p_16_2_FULL_200M \
  --out-dir build/llm_models/qwen35_0.8b_bundle \
  --block-size 128 --prefill-m-tiers 8,16,32 \
  --parallel-profile llm_decoder --workers 4

# Export from a local pre-exported ONNX file (Qwen3.5-0.8B)
python3 software/llm/export_llm.py \
  --from-onnx build/llm_models/onnx-community__Qwen3.5-0.8B-ONNX/src/onnx/model_q4f16.onnx \
  --hw-dir build/demo_pcie_xcku5p_16_2_FULL_200M \
  --out-dir build/llm_models/qwen35_0.8b_bundle \
  --block-size 128 --prefill-m 32 --workers 4

# Dual-core sharded bundle (auto detects litenpu_num_cores=2 from csr.csv -> llm_decoder)
python3 software/llm/export_llm.py \
  --from-onnx build/llm_models/onnx-community__Qwen2.5-0.5B-Instruct-ONNX/src/onnx/model_q4f16.onnx \
  --hw-dir build/demo_pcie_xcku5p_16_2_FULL_200M \
  --out-dir build/llm_models/onnx-community__Qwen2.5-0.5B-Instruct-ONNX/bundle_tp2 \
  --parallel-profile llm_decoder --prefill-m 32 --workers 4

# Single-core baseline bundle for A/B comparison (--parallel-profile serial)
python3 software/llm/export_llm.py \
  --from-onnx build/llm_models/onnx-community__Qwen2.5-0.5B-Instruct-ONNX/src/onnx/model_q4f16.onnx \
  --hw-dir build/demo_pcie_xcku5p_16_2_FULL_200M \
  --out-dir build/llm_models/onnx-community__Qwen2.5-0.5B-Instruct-ONNX/bundle \
  --parallel-profile serial --prefill-m 32 --workers 4
```

### Optimal LLM Export & Chat Defaults

Both `--from-hf` (`HfSafetensorsExporter`) and `--from-onnx` (`OnnxRewriteExporter`) in `export_llm.py` enable optimal LLM export defaults out of the box (each with an explicit opt-out flag):

- **`--ep-embed-mode 0` (LLM tools only)**: Under `--output-format epcontext`, LLM bundles default to relative external sidecars (`epctx/` / `pkgs/`) instead of embedding multi-hundred-MB payloads into `model.onnx` (avoids the 2 GiB protobuf limit; generic non-LLM tools keep `--ep-embed-mode 1`). Pass `--ep-embed-mode 1` to embed bytes directly.
- **`--slice-lm-head-last-token` (`slice_lm_head_last_token=True`)**: When retaining a host LM head (`--lm-head-dtype fp16` for SafeTensors export or `--lm-head-dtype keep` for ONNX rewrite), inserts an opset-17 last-token `Slice` (`[B, S, H] -> [B, 1, H]`) before `final_norm` / `lm_head` to eliminate wasted prefill LM-head compute with 0-ULP last-token equivalence (`--no-slice-lm-head-last-token` to disable).
- **`--onchip-io-staging force_m1`**: Stages both `M=1` decode and `M>1` prefill island inputs in the ONCHIP scratchpad whenever the arena fits (`auto` or `off` to override).
- **`--internal-tile-blocked auto`**: Enables internal tile-blocked activation layout automatically (`off` to disable).
- **`--enable-wrapper-fusion` (`enable_wrapper_fusion=True`)**: Emits adapter-local per-island wrapper fusion attributes (`--no-wrapper-fusion` to disable).
- **`ChatConfig.merge_pending_token=True` (`--merge-pending-token`)**: Multi-turn chat folds the prior turn's trailing pending token into the next turn's prefill, saving one standalone `M=1` forward per turn (`--no-merge-pending-token` to restore the legacy standalone forward).
- **Recommended multi-length prefill tiers (`--prefill-m-tiers`)**: Left unset (`None`) by default to preserve fast single-`--prefill-m` exports and unit tests. For production multi-length LLM serving, pass `--prefill-m-tiers 8,16,32` (or `1,8,16,32`) so short/medium/long prompts pick the closest compiled strip tier with `1x` shared weight VRAM.

### Pure-HW LM-Head Offload (`--lm-head-dtype w4`)

Both `export_llm.py --from-onnx ... --lm-head-dtype w4` (default `keep`) and `export_llm.py --from-hf ... --lm-head-dtype w4` (default `fp16`) compile the LM head as a dedicated pure-HW W4A8 NPU `lm_head` island with **0 CPU fallback steps**: dense FP16/FP32 weights are quantized with a calibrated per-token unit output scale, while an existing packed `MatMulNBits` LM head is offloaded with its prepacked weights and zero re-quantization loss. The manifest records `lm_head_island` (export) or the `lm_head` island entry (rewrite), and `verify_bundle_hw_parity` checks it alongside the decoder islands.

Large vocabularies are auto-sharded to satisfy v6 plan limits (64-byte templates capped at 64 KiB per step, plus uint16 `out_c`/output headers): `compile_planned_w4_islands_batch` raises each island's shard count to `max(policy shards, auto-min shards)`. For example, Qwen3.5's `N=248320` at `tile_n=32` uses **8 shards** (the plugin cap is `LITENPU_ORT_MAX_SHARDS=8`), while geometries needing more shards fail deterministically with a clear error.

---

## 5. Unified Inference & Multi-Turn Chat CLI (`chat_llm.py`)

A single CLI (`software/llm/chat_llm.py` or `python3 -m litenpu.software.llm chat`, with `run` alias) drives both backends (`--backend ort` default, or `--backend genai`) and both execution modes (`--mode auto|run|chat`, where `auto` selects `chat` on `--chat`/`--turn` or when no `--prompt` is passed, and `run` on `--prompt`):

```bash
# 1) Single-turn generation + 0-ULP silicon parity check + JSON telemetry (pure ORT)
python3 software/llm/chat_llm.py \
  --backend ort \
  --bundle-dir build/llm_models/onnx-community__Qwen2.5-0.5B-Instruct-ONNX/bundle_tp2 \
  --plugin build/demo_pcie_xcku5p_16_2_FULL_200M/liblitenpu_ort.so \
  --hw-dir build/demo_pcie_xcku5p_16_2_FULL_200M \
  --uri npu:// --verify-hw-parity --parity-layers 2 \
  --max-new-tokens 64 \
  --prompt "What is an FPGA and why is it useful for AI acceleration?" \
  --json-out build/llm_run_metrics.json

# 2) Same bundle via onnxruntime-genai C++ Generator
python3 software/llm/chat_llm.py \
  --backend genai \
  --bundle-dir build/llm_models/onnx-community__Qwen2.5-0.5B-Instruct-ONNX/bundle_tp2 \
  --plugin build/demo_pcie_xcku5p_16_2_FULL_200M/liblitenpu_ort.so \
  --hw-dir build/demo_pcie_xcku5p_16_2_FULL_200M \
  --uri npu:// --max-new-tokens 64 \
  --prompt "What is an FPGA and why is it useful for AI acceleration?"

# 3) Scripted multi-turn chat with incremental KV-cache reuse
python3 software/llm/chat_llm.py \
  --backend ort \
  --bundle-dir build/llm_models/onnx-community__Qwen2.5-0.5B-Instruct-ONNX/bundle_tp2 \
  --uri npu:// \
  --turn "My name is Alice and I work on FPGAs." \
  --turn "What is my name and field?" \
  --turn "/stats"

# 4) Interactive REPL chat (or via module entrypoint)
python3 -m litenpu.software.llm chat \
  --backend ort --chat \
  --bundle-dir build/llm_models/onnx-community__Qwen2.5-0.5B-Instruct-ONNX/bundle_tp2 \
  --uri npu://

# 5) LiteNPUExecutionProvider (Plugin EP) mode
python3 software/llm/chat_llm.py \
  --backend ort --ep plugin_ep \
  --ep-plugin build/demo_pcie_xcku5p_16_2_FULL_200M/liblitenpu_ort_ep.so \
  --bundle-dir <epcontext_bundle> --uri npu:// \
  --prompt "Explain quantized matrix multiplication in one sentence."

# 6) Inspect bundle metadata, detected model adapter, and backend compatibility without loading
python3 software/llm/chat_llm.py --inspect-only --bundle-dir <bundle_dir>
```

### Qwen3.5 Image Input (Single-Turn & Multi-Turn ORT)

`export_llm.py --from-onnx` (`OnnxRewriteExporter`) copies vision sidecars (`vision_encoder*.onnx` + external `.onnx_data`, `processor_config.json`, `preprocessor_config.json`, `chat_template.jinja`) into the bundle and records `vision_encoder_model` / `processor_config` / `preprocessor_config` (+ `chat_template`) in `llm_manifest.json` when present. `Qwen35VisionAdapter` runs the host ORT CPU vision encoder lazily and merges image features into decoder `inputs_embeds` with 3D MRoPE positions on the NPU:

```bash
# Single-turn multimodal inference (pure ORT)
python3 software/llm/chat_llm.py \
  --backend ort \
  --bundle-dir <vision_bundle> \
  --uri npu:// \
  --image photo.png --prompt "Describe the image briefly." --max-new-tokens 16

# Multi-turn multimodal chat with persistent 3D MRoPE rope_delta & cached visual features
python3 software/llm/chat_llm.py \
  --backend ort \
  --bundle-dir <vision_bundle> \
  --uri npu:// --max-new-tokens 16 \
  --turn "/image photo.png" \
  --turn "Describe the image briefly." \
  --turn "What did I just show you?" \
  --turn "/stats"
```

- `--image PATH` (repeatable) attaches image(s) before user text (ChatML/Qwen3.5 templates only; rejected with `--raw-prompt`). Effective resize pixels are capped at `min(--image-max-pixels or 262144, processor longest_edge)` (<=256 visual tokens; 1080p inputs are downscaled safely). Preprocessing requires `cv2`, plus `image_token_id`, `vision_start_token_id`, and `vision_end_token_id` in `tokenizer.json` / manifest `llm_config`.
- In chat mode, `/image PATH [PATH...]` queues images for the next turn, `/image clear` clears pending images, and `/image` / `/image status` displays capability + pending metadata. Later text-only turns continue using `past_len + rope_delta`; later image turns recompute full-sequence 3D MRoPE positions and prefill only delta embeddings. Context compaction accounts for expanded visual tokens and evicts whole turns without splitting an image block.
- Unsupported bundles/templates/backends (including `--backend genai`, non-vision Qwen3, DeepSeek, or Gemma) print a truthful `unsupported` hint and leave state unchanged; `--image` on an unsupported setup exits with code 2.

### Backend Comparison (`--backend ort` vs `--backend genai`)

- **`--backend ort` (default)**: Pure `onnxruntime` (zero `onnxruntime-genai` import). Caps ORT intra-op CPU threads (`--ort-threads`, default `min(4, cpu_count)`) to avoid PCIe IRQ contention. Supports CustomOp (`--ep custom_op`) and Plugin EP (`--ep plugin_ep`), hybrid GDN state (`state_layout=hybrid_gdn`), Qwen3.5 3D MRoPE vision, and host-RAM KV slot export/import (`OrtKvSlotState`).
- **`--backend genai`**: Delegates search/sampling, streaming detokenization, and C++ KV-cache management to `onnxruntime-genai` (`og.Config` / `og.Model` / `og.Generator`) without importing `onnxruntime`. Registers `liblitenpu_ort.so` dynamically in memory via `cfg.overlay(...)` so on-disk `genai_config.json` remains 100% portable (`ensure_genai_config()` repairs stale IO entries while keeping valid upstream overrides).
  - Supports flat text-decoder KV-cache bundles (`qwen2` including DeepSeek-R1-Distill-Qwen, `qwen3`, `gemma3_text`).
  - Fails fast (exit code 2 with copy-pasteable `--backend ort` commands) on hybrid-GDN state (`past_conv`/`past_recurrent`), multimodal vision bundles, `inputs_embeds`-only decoders with `embed_tokens_model`, scalar `num_logits_to_keep`, or unknown `model_type`. The `custom_ops_library` overlay path is preflighted against GenAI 0.20's allowed directories (model folder or current working directory).

### Interactive REPL Commands, `--thinking`, and `--effort`

Shared REPL slash commands (`ChatSession`):
`/help`, `/stats`, `/history`, `/undo`, `/retry`, `/clear`, `/system <text>`, `/temp <f>`, `/top_p <f>`, `/top_k <i>`, `/rep <f>`, `/max_tokens <i>`, `/thinking on|off|status`, `/effort low|medium|high|off|status`, `/image [PATH...]|clear|status`, `/exit`.

- **`--thinking` / `--no-thinking` and `/thinking on|off|status`**: Default is **off** (`--no-thinking`). Supported on thinking-capable adapters (`qwen3`, `qwen3.5`, `deepseek` — and ChatML templates declaring `enable_thinking`/`<think>`):
  - **Qwen3.5** (`open_on_true`): `thinking=True` -> `<|im_start|>assistant\n<think>\n`; `thinking=False` -> `<|im_start|>assistant\n<think>\n\n</think>\n\n`.
  - **Qwen3** (`closed_on_false`): `thinking=True` -> `<|im_start|>assistant\n`; `thinking=False` -> `<|im_start|>assistant\n<think>\n\n</think>\n\n`.
  - **DeepSeek** (`deepseek`): emits `<think>...</think>` natively without injecting a prompt-side `<think>` prefix.
  - Plain ChatML (`qwen2.5`), `gemma` (`<bos><start_of_turn>...<end_of_turn>`, with system prompt prepended to the first user turn and `template_owns_special_tokens=True` to avoid duplicate `<bos>`), `llama3`, `mistral`, `zephyr`, and `plain` print `THINKING_UNSUPPORTED_HINT` and keep state unchanged.
  - Per-turn `thinking` settings are recorded on `ChatTurnRecord` for faithful KV rebuilds. By default `<think>...</think>` reasoning is filtered from stdout (`--show-thinking` displays it ANSI-dimmed on TTY) and split into `reasoning` vs `response`.
- **`--effort {low,medium,high,off}` and `/effort`**: Truthfully **unsupported** — the Jinja-free manual formatter never injects synthetic `Reasoning effort:` directives. Requesting a non-off effort prints an explanatory hint and keeps state off (`supports_reasoning_effort=false`, while `/stats` reports raw `template_mentions_reasoning_effort`).

---

## 6. OpenAI-Compatible HTTP Serving (`serve_llm.py`)

`software/llm/serve_llm.py` (also reachable via `python3 -m litenpu.software.llm serve`) wraps any compiled LiteNPU LLM bundle behind a FastAPI + Uvicorn OpenAI-compatible HTTP/SSE API.

### Installation

```bash
pip install -e ".[serve]"
# installs fastapi>=0.100, uvicorn>=0.23, pydantic>=2.0
```

### Launch Examples

```bash
# Pure-ORT backend with 8-slot host-RAM LRU KV cache on live FPGA
python3 software/llm/serve_llm.py \
  --bundle-dir build/llm_models/onnx-community__Qwen2.5-0.5B-Instruct-ONNX/bundle_tp2 \
  --backend ort --uri npu:// \
  --host 0.0.0.0 --port 8000 \
  --max-kv-slots 8 --max-kv-ram-mib 1024

# Via package module entrypoint with Bearer API key & Plugin EP
LITENPU_OPENAI_API_KEY=sk-local-dev \
python3 -m litenpu.software.llm serve \
  --bundle-dir <epcontext_bundle> \
  --backend ort --ep plugin_ep --uri npu:// \
  --host 127.0.0.1 --port 8000 --max-kv-slots 8

# GenAI backend (runs single-slot without external KV slot export)
python3 software/llm/serve_llm.py \
  --bundle-dir build/llm_models/onnx-community__Qwen2.5-0.5B-Instruct-ONNX/bundle_tp2 \
  --backend genai --uri npu:// --port 8000
```

### Supported Endpoints

| Method & Path | Auth | Behavior |
|---|---|---|
| `GET /health` | Public | Server readiness (`status`), `model_id`, `backend`, `uri`, `device_name`, `vram_allocated_mib`, `supports_vision`, `supports_thinking`, `kv_cache` pool telemetry, and live `hw_telemetry` |
| `GET /v1/models` | Optional Bearer | OpenAI model list containing the active model card and `capabilities` (`vision`, `thinking`, `kv_cache_pool`) |
| `GET /v1/models/{model_id}` | Optional Bearer | Model card lookup (returns OpenAI-formatted `404` on unknown model ID) |
| `POST /v1/chat/completions` | Optional Bearer | Sync JSON or SSE (`stream: true`), `stream_options: {"include_usage": true}`, `chat_template_kwargs: {"enable_thinking": true\|false}` (emits `reasoning_content` separated from `content`), and Qwen3.5 multimodal `image_url` (`data:image/...;base64,...`; local paths disabled by default unless `--allow-local-image-paths`) |
| `POST /v1/completions` | Optional Bearer | Raw text completion (sync JSON or SSE `stream: true`, `stream_options.include_usage`, optional `echo`) |

- **Authentication**: Passing `--api-key <key>` or setting `$LITENPU_OPENAI_API_KEY` enforces `Authorization: Bearer <key>` on all `/v1/*` endpoints while keeping `GET /health` accessible for liveness probes.
- **Quick `curl` test**:

```bash
# Streaming chat with thinking separation + usage telemetry
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-LiteNPU-Session: alice-1" \
  -d '{
    "model": "Qwen2.5-0.5B-Instruct",
    "messages": [
      {"role": "system", "content": "Be concise."},
      {"role": "user", "content": "What is an FPGA?"}
    ],
    "max_tokens": 64,
    "stream": true,
    "stream_options": {"include_usage": true},
    "chat_template_kwargs": {"enable_thinking": false}
  }'
```

### Multi-Slot Host-RAM LRU KV Cache (`--max-kv-slots`, `--max-kv-ram-mib`)

Because FPGA inference executes on a shared device while host RAM is abundant, the pure-ORT backend (`--backend ort`, `supports_kv_slot_export=True`) pairs `OrtMultiTurnBackend`'s `OrtKvSlotState` snapshot export/import with `HostLruKvCachePool` (`software/llm/frontend/kv_cache_pool.py`):

- **Concurrent Multi-User / Multi-Conversation Reuse**: Up to `--max-kv-slots` (default `8`; `0` disables) host-RAM KV/state snapshots (optionally bounded by `--max-kv-ram-mib`) are retained across interleaved users and conversations. Requests are keyed by OpenAI `user`, the `X-LiteNPU-Session` HTTP header, or `session_id`, and matched by **longest common token prefix (LCP)** (ranking by usable LCP length, user-key match, exact continuation, and LRU recency).
- **Non-Destructive Branching & Shared System Prompts**: Exact same-owner continuations update their slot in place; when another user or a branched conversation shares a system/history prefix, the pool imports the matched prefix slice non-destructively and commits the new trajectory into a forked slot (`forks` counter).
- **Hybrid-GDN & Multimodal Safety**: For hybrid linear-attention/GDN models (`has_fixed_states=True`, e.g. Qwen3.5), recurrent/conv states cannot be truncated to a shorter proper prefix, so the pool enforces **exact-continuation-only** reuse (`usable_lcp >= len(cached_ids)`). For multimodal prompts, LCP matching never splits inside an image token run (`mm_token_type_ids == 1`) and verifies leading SHA-256 `image_signatures` match before reuse.
- **Observability**:
  - Every response's `usage.prompt_tokens_details.cached_tokens` reports the exact count of prompt tokens served from the KV pool instead of re-prefilled.
  - `GET /health` exposes `kv_cache` counters (`enabled`, `supported`, `max_slots`, `max_ram_mib`, `active_slots`, `total_ram_mib`, `hits`, `misses`, `forks`, `evictions`, `reused_tokens`, `prefilled_tokens`, and per-slot summaries).
- **GenAI Backend Note**: `--backend genai` (`supports_kv_slot_export=False`) manages its KV cache internally inside C++ `og.Generator` and runs **single-slot** without external host-RAM KV slot export (`/health` reports `kv_cache.supported: false`).

---

## 7. Extension Guides

### A. Adding a New LLM Exporter

Built-in exporters are registered lazily in `software/llm/export/registry.py` (`hf` -> `HfSafetensorsExporter`, `onnx` -> `OnnxRewriteExporter`) so querying `list_exporters()` / `get_exporter_spec()` never imports `onnxruntime` or heavy exporter modules until `create_exporter()` is called.

To add a new exporter (e.g., GGUF or custom checkpoint format), subclass `BaseLlmExporter` from `litenpu.software.llm.export.base` and register it via `@register_exporter`:

```python
from pathlib import Path
from typing import Any

from litenpu.common import HardwareConfig
from litenpu.software.llm.export.base import (
    BaseLlmExporter,
    LlmExportOptions,
    attach_optional_manifest_fields,
    build_hw_geometry_dict,
    write_llm_manifest,
)
from litenpu.software.llm.export.registry import register_exporter


@register_exporter("my_format", default_lm_head_dtype="fp16")
class MyFormatExporter(BaseLlmExporter):
    name = "my_format"
    default_lm_head_dtype = "fp16"
    description = "Custom checkpoint format -> LiteNPU W4A8 bundle exporter."

    def export(
        self,
        source: Path | str,
        hw_cfg: HardwareConfig,
        out_dir: Path,
        options: LlmExportOptions | None = None,
    ) -> dict[str, Any]:
        opts = options or LlmExportOptions()
        lm_head_dtype = self.resolve_lm_head_dtype(opts.lm_head_dtype)
        # Compile islands into out_dir / "pkgs", write model.onnx, then finalize manifest:
        manifest: dict[str, Any] = {
            "source_model_id": str(source),
            "lm_head_dtype": lm_head_dtype,
            "hw_geometry": build_hw_geometry_dict(hw_cfg),
        }
        attach_optional_manifest_fields(
            manifest,
            output_format=opts.output_format,
            ep_embed_mode=opts.ep_embed_mode,
        )
        write_llm_manifest(out_dir, manifest)
        return manifest
```

### B. Adding a New Execution Backend

Implement `BaseLlmRunner` and `BaseMultiTurnBackend` from `litenpu.software.llm.backend.base`, then register via `@register_backend` (or register lazily with `module_path` in `software/llm/backend/registry.py` so heavy runtime libraries are never imported until requested):

```python
from litenpu.software.llm.backend.base import BaseLlmRunner, BaseMultiTurnBackend
from litenpu.software.llm.backend.registry import register_backend

@register_backend(
    "my_backend",
    supports_vision=False,
    supports_kv_slot_export=False,
    description="Custom execution backend.",
)
class MyRunner(BaseLlmRunner):
    engine = "my_backend"
    def close(self) -> None: ...
    def generate(self, prompt: str, **kwargs) -> dict: ...

@register_backend("my_backend")
class MyMultiTurnBackend(BaseMultiTurnBackend):
    engine = "my_backend"
    supports_kv_slot_export = False
    def close(self) -> None: ...
    def encode(self, text: str) -> list[int]: ...
    def decode(self, ids: list[int]) -> str: ...
    def token_to_id(self, tok_str: str) -> int | None: ...
    def kv_token_count(self) -> int: ...
    def prev_turn_closed(self, turn_end_tok_id: int | None) -> bool: ...
    def kv_stats(self) -> dict: ...
    def snapshot(self): ...
    def can_rollback(self, snap) -> bool: ...
    def rollback(self, snap) -> None: ...
    def reset(self) -> None: ...
    def rebuild_from_ids(self, full_ids: list[int], *, images=None) -> None: ...
    def prefill_and_decode(self, delta_ids: list[int], *, stop_strings, stream, images=None, on_delta=None) -> dict: ...
```

### C. Adding a New Model or Vision Adapter

**9 Built-In Model Adapters** (auto-detected by `detect_model_adapter()` or selected via `--template`):

| Canonical Name | Class | Family | Thinking | Vision / Notes |
|---|---|---|---|---|
| `qwen2.5` | `Qwen25ModelAdapter` | `chatml` | No | Aliases: `qwen2`, `qwen25`, `chatml` |
| `qwen3` | `Qwen3ModelAdapter` | `chatml` | Yes (`closed_on_false`) | Aliases: `qwen3_moe` |
| `qwen3.5` | `Qwen35ModelAdapter` | `chatml` | Yes (`open_on_true`) | Paired with `Qwen35VisionAdapter` (3D MRoPE); aliases: `qwen35`, `qwen3_5`, `qwen3_5_text`, `qwen3_5_moe`, `qwen3_5_moe_text` |
| `gemma` | `GemmaModelAdapter` | `gemma` | No | `<start_of_turn>`/`<end_of_turn>`, owns `<bos>`; aliases: `gemma2`, `gemma3`, `gemma3_text`, `gemma3_vl_text` |
| `llama3` | `Llama3ModelAdapter` | `llama3` | No | Aliases: `llama`, `llama3.1`, `llama3.2` |
| `mistral` | `MistralModelAdapter` | `mistral` | No | Aliases: `mixtral` |
| `zephyr` | `ZephyrModelAdapter` | `zephyr` | No | Aliases: `tinyllama`, `smollm_zephyr` |
| `deepseek` | `DeepSeekModelAdapter` | `deepseek` | Yes (native) | `<｜User｜>`/`<｜Assistant｜>`; aliases: `deepseek_r1`, `deepseek_v2`, `deepseek_v3` |
| `plain` | `PlainModelAdapter` | `plain` | No | Fallback plain prompt formatter; aliases: `generic`, `raw` |

To add a new model family (optionally with a custom `BaseVisionAdapter`), subclass `BaseModelAdapter` and decorate with `@register_model_adapter`:

```python
from litenpu.software.llm.model.base import BaseModelAdapter, BaseVisionAdapter
from litenpu.software.llm.model.registry import register_model_adapter

class MyVisionAdapter(BaseVisionAdapter):
    name = "my_vision"
    def supports_bundle(self, bundle_dir, *, manifest=None) -> bool: ...
    def resolve_artifacts(self, bundle_dir, *, manifest=None): ...
    def format_image_placeholder(self, num_tokens: int = 1) -> str: ...
    def encode_image(self, image, *, bundle_dir, manifest=None, max_pixels=None): ...
    def prepare_inputs_embeds(self, token_ids, images, *, embed_fn, bundle_dir, manifest=None, max_pixels=None): ...
    def close(self) -> None: ...

@register_model_adapter
class MyModelAdapter(BaseModelAdapter):
    name = "my_model"
    family = "my_family"
    aliases = ("my_model_v1",)
    model_types = ("my_model",)
    architectures = ("MyModelForCausalLM",)
    turn_end_token = "<|eot|>"
    stop_strings = ("<|eot|>",)

    @classmethod
    def matches(cls, model_config=None, tokenizer_config=None, tokenizer_chat_template=None) -> int:
        return cls._config_match_score(model_config)

    def format_assistant_prefix(self, *, enable_thinking=None, effort="off") -> str: ...
    def render_first_turn(self, system_prompt, user_prompt, *, enable_thinking=None, effort="off", num_images=0) -> str: ...
    def render_next_turn(self, user_prompt, *, prev_closed=False, enable_thinking=None, effort="off", num_images=0) -> str: ...
    def render_messages(self, messages, *, add_generation_prompt=True, enable_thinking=None, effort="off") -> str: ...
```

### D. Adding a New Frontend

Subclass `BaseLlmFrontend` and register via `@register_frontend` (the built-in frontends are `cli` -> `CliLlmFrontend` and `openai` -> `OpenAIServerFrontend`):

```python
import argparse
from litenpu.software.llm.frontend.base import BaseLlmFrontend
from litenpu.software.llm.frontend.registry import register_frontend

@register_frontend("grpc", description="Custom gRPC serving frontend.")
class GrpcLlmFrontend(BaseLlmFrontend):
    name = "grpc"
    description = "Custom gRPC serving frontend."

    @classmethod
    def build_arg_parser(cls) -> argparse.ArgumentParser:
        p = super().build_arg_parser()
        p.add_argument("--bundle-dir", required=True)
        return p

    def run(self, args: argparse.Namespace) -> int:
        # Use backend.registry.create_multiturn_backend(...) & model.registry.detect_model_adapter(...)
        return 0
```

---

## 8. Measured Live RK-XCKU5P Dual-Core Performance (`2x 200 MHz`, `FULL`, `npu://`)

| Workload / Mode | Single-Core / 1-Shard Baseline | Dual-Core Parallel (`spec/parallel_policy.json`) | Speedup | Parity / Errors |
|---|---:|---:|---:|:---:|
| **Qwen2.5-0.5B** `M=1` Decode (`bundle_tp2`, GenAI) | `4.80 tok/s` (`208.3 ms/tok`) | **`6.27 tok/s`** (`159.6 ms/tok`) | **`1.31x`** | 0-ULP / exact tokens, `failed=0` |
| **Qwen2.5-0.5B** Short Prefill (`S=28..32`, `bundle_tp2`) | `1018.9 ms` (`27.5 tok/s`) | **`829.0 ms`** (`33.8 tok/s`) | **`1.23x`** | 0-ULP / `0.94x` warm VRAM (`251.8 MiB`) |
| **SmolLM2-135M** `M=1` Decode (`bundle_tp2`, ORT & GenAI) | `13.62–13.73 tok/s` | **`14.89–14.91 tok/s`** | **`1.09x`** | 0-ULP / `0.94x` warm VRAM (`90.9 MiB`) |
| **SmolLM2-135M** Warm Prefill (`S=41`, folded `ROW_STRIP`) | `87.08 tok/s` (`470.8 ms`) | **`109.05 tok/s`** (`376.0 ms`) | **`1.25x`** | 0-ULP / `[1020, 1020]`, `failed=0` |
| **BATCH_SPLIT** 4-Layer QDQ CNN (`B=4`) | `2.824 ms` (`4x B=1`) | **`1.865 ms`** (`1x B=4`) | **`1.51x`** | 0-ULP / `[60, 60]` |
| **DAG_BRANCH** YOLO Dual-Head (`B=1`) | `2.075 ms` (`serial`) | **`1.728 ms`** (`dag_branch`) | **`1.20x`** | 0-ULP / `[30, 30]` |
| **TENSOR_SHARD** Wide Conv `[1,512,8,8]` (`B=1`) | `1.104 ms` (`serial`) | **`0.872 ms`** (`tensor_shard`) | **`1.27x`** | 0-ULP / `[30, 30]` |
| **ROW_STRIP** ViT `[1,197,256->512]` (dynamic strips) | `3.152 ms` (`strip_batch=0`) | **`2.651 ms`** (`strip_batch=1`) | **`1.19x`** | 0-ULP / `[105, 105]` |

---

## 9. Scaling Guide (`135M` to `7B+` on `16 GiB` VRAM)

| Scale | Example Model | Layers / `D` / `FFN` | Est. 1x NPU Weight VRAM | Recommended `--lm-head-dtype` |
|-------|---------------|----------------------|-------------------------|-------------------------------|
| `135M` | `SmolLM2-135M-Instruct` | 30 / 576 / 1536 | `~59 MiB` | `fp16` |
| `0.5B` | `Qwen2.5-0.5B-Instruct` | 24 / 896 / 4864 | `~195 MiB` | `fp16` or `w4` |
| `1.24B` | `Llama-3.2-1B-Instruct` | 16 / 2048 / 8192 | `~530 MiB` | `w4` |
| `7B` | `Qwen2.5-7B` (`16 GiB` target) | 28 / 3584 / 18944 | `~3.8 GiB` | `w4` |

---

## 10. Verification Suites

```bash
LITENPU_HW_URI=npu:// LITENPU_HW_BUILD_DIR=build/demo_pcie_xcku5p_16_2_FULL_200M \
  python3 -m unittest \
    test/test_parallel_group_and_policy.py \
    test/test_ort_parallel_modes.py \
    test/test_llm_vram_sharing.py \
    test/test_ort_llm_dynamic_m.py \
    test/test_llm_export_and_7b_scale.py \
    test/test_llm_lm_head_offload.py \
    test/test_llm_model_config.py \
    test/test_llm_qwen35_rewrite.py \
    test/test_ort_llm_hybrid_state.py \
    test/test_onnx_llm_rewriter.py \
    test/test_ort_genai_litenpu.py \
    test/test_qwen35_image_input.py \
    test/test_chat_multi_turn.py \
    test/test_chat_thinking_effort.py \
    test/test_chat_gemma_template.py \
    test/test_chat_qwen35_image.py
```

---

## 11. Future Optimization Reference: Zero-Copy In-Place KV-Cache (`GroupQueryAttention`)

> **Reference Note Only (Not Implemented):** This section records an optional future optimization direction for host-side KV-cache and attention execution; no code changes are implied at present.

- **Zero Hardware / Driver / Compiler Changes**: No modifications are needed in FPGA RTL (`core/`), the C driver (`driver/`), or the v6 compiler (`compiler/`).
- **Pure-Python Graph-Level Switch (`~100–200 LOC`)**: Add an optional flag in `software/llm/export_llm.py` (`software/llm/export/{hf_exporter,onnx_exporter}.py`) that lowers the decomposed host ONNX Attention subgraph (`Concat` + `Tile` + `MatMul` + `Softmax` + `MatMul`) into ONNX Runtime CPU's native fused `com.microsoft::GroupQueryAttention` operator and enables `"past_present_share_buffer": true` (pre-allocated in-place KV-cache buffer sharing in `genai_config.json` / ORT IO binding).
- **Key Benefit**: Directly reuses upstream ONNX Runtime's mature zero-copy in-place KV-cache management and AVX-512 FlashAttention CPU kernels, while keeping LiteNPU's hardware tile engine, compiler, and C runtime minimal and cleanly decoupled.
- **核心思路备忘**：完全不用动 FPGA RTL、C 驱动或 v6 编译器——只需在 Python 导出/改写器（`software/llm/export_llm.py` / `software/llm/export/{hf_exporter,onnx_exporter}.py`）里加一个可选开关，把 Host 侧的散装 Attention 子图生成为 ORT CPU 原生加速的 `com.microsoft::GroupQueryAttention` 并打开 `"past_present_share_buffer": true`。这样用一两百行纯 Python 图改写代码，就能直接复用工业界成熟的零拷贝原地 KV-Cache + AVX-512 FlashAttention 加速，同时保持 LiteNPU 硬件与驱动的纯粹和简洁。
