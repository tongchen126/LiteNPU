# LiteNPU LLM Performance Report (RK-XCKU5P, 220 MHz FULL)

Complete end-to-end LLM throughput measurements for the supported LiteNPU
W4A8 ONNX/LLM toolchain on the live RK-XCKU5P PCIe FPGA. All numbers are
wall-clock measurements over the production OpenAI-compatible server
(`software/llm/serve_llm.py`) with `npu://0`, including the host ORT graph,
the LiteNPU ORT plugin, host/device transfers, and NPU execution.

- **Measurement date:** 2027-01-01
- **Hardware build:** `build/demo_pcie_mig_xcku5p_16_2_FULL_220M`
- **Benchmark tool:** `bench/onnx_llm/` (`python3 bench/onnx_llm/cli.py`)
- **Raw results:** `build/llm_benchmark/final/all_models.json`, `build/llm_benchmark/final/all_models.md`, per-model JSON/server logs under `build/llm_benchmark/final/`
- **Status:** all 8 benchmarked bundles use `npu://0`; every run reported
  `failed_jobs=0` and `total_cpu_fallback_steps=0`.

## 1. Summary

Measured models and headline throughput:

| Model | Arch / Layers / Hidden / Vocab | Est. 1x VRAM (MiB) | Prefill fit (tok/s) | Prefill@512 (tok/s) | Decode fit (tok/s) | Decode (ms/tok) | 512p+64 decode (tok/s) | TTFT short (s) | C=4 aggregate (tok/s) | Failed jobs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `HuggingFaceTB/SmolLM2-135M-Instruct` | llama / 30 / 576 / 49152 | 58.7 | 272.8 | 311.7 | 19.54 | 51.2 | 19.32 | 0.234 | 20.68 | 0 |
| `onnx-community/gemma-3-270m-it-ONNX` | gemma3_text / 18 / 640 / 262144 | 55.2 | 344.7 | 347.5 | 23.29 | 42.9 | 24.26 | 0.231 | 25.41 | 0 |
| `onnx-community/Qwen2.5-0.5B-Instruct-ONNX` | qwen2 / 24 / 896 / 151936 | 195.4 | 104.8 | 119.2 | 10.55 | 94.8 | 9.64 | 0.545 | 9.80 | 0 |
| `Qwen/Qwen3-0.6B` | qwen3 / 28 / 1024 / 151936 | 240.2 | 99.5 | 108.0 | 9.77 | 102.4 | 8.55 | 0.564 | 9.55 | 0 |
| `Qwen/Qwen3.5-0.8B` | qwen3_5 / 24 / 1024 / 248320 | 271.2 | 98.9 | 97.0 | 7.80 | 128.2 | 8.09 | 0.755 | 7.75 | 0 |
| `unsloth/Llama-3.2-1B-Instruct` | llama / 16 / 2048 / 128256 | 526.3 | 54.1 | 54.3 | 5.63 | 177.6 | 5.87 | 1.259 | 5.14 | 0 |
| `onnx-community/DeepSeek-R1-Distill-Qwen-1.5B-ONNX` | qwen2 / 28 / 1536 / 151936 | 710.2 | 41.0 | 40.3 | 4.83 | 207.0 | 5.09 | 2.038 | 4.56 | 0 |
| `Qwen/Qwen3.5-2B` | qwen3_5 / 24 / 2048 / 248320 | 742.3 | 41.4 | 40.0 | 4.01 | 249.2 | 4.06 | 2.016 | 3.65 | 0 |

Key observations:

- **Prefill scales with model size / decoder compute:** from ~345 tok/s for
  Gemma-3-270M to ~40 tok/s for Qwen3.5-2B and DeepSeek-R1-Distill-Qwen-1.5B.
- **Decode is host-path and host/device-bound:** from ~24 tok/s for
  Gemma-3-270M down to ~4 tok/s for Qwen3.5-2B. Per-token latency includes
  host ORT nonlinear/attention ops, per-island C-ABI job submission, and the
  host LM head for HF exports.
- **Concurrency does not increase aggregate throughput:** the current
  OpenAI server serializes model execution on the device; C=4 aggregate is
  close to C=1 for every model.
- **All models have zero CPU fallback steps:** the decoder linear projections
  are entirely on the NPU; the remaining work is the intended host ORT graph
  (norms, RoPE/gated attention, GDN recurrence, SwiGLU, residual add, and
  retained host LM head).
- **Host-load caveat:** two unrelated Vivado builds (`225M` and `200M`
  targets) started at 11:28 and competed for host CPU/memory bandwidth.
  The six models measured 10:38–11:03 (Gemma-3-270M, Qwen2.5-0.5B,
  Qwen3-0.6B, Qwen3.5-0.8B, Llama-3.2-1B, DeepSeek-1.5B) ran before those
  builds; SmolLM2-135M (11:31) and Qwen3.5-2B (11:39) ran while they were
  active and are therefore conservative. Retests of Qwen3.5-0.8B under the
  same background load were 5–15% slower than the clean 10:50 run; see §5.

## 2. Hardware and Software Environment

### 2.1 FPGA and device

| Item | Value |
|---|---|
| Board / FPGA | AliExpress RK-XCKU5P, XCKU5P-FFVB676-2-I |
| PCIe endpoint | `07:00.0` (`10ee:9034`), PCIe Gen3 x4 (`8.0 GT/s x4`) |
| Bitstream | `build/demo_pcie_mig_xcku5p_16_2_FULL_220M/fpga.bit` |
| Live NPU clock | **220 MHz** (`npu_clk_hz=220000000` from device `hw_info`) |
| Live system clock | 100 MHz (`sys_clk_hz=100000000`) |
| Feature mask | `0x0F` = `FULL` (`CORE_BASE`, `POINTWISE`, `SPATIAL2D`, `TRANSFORMER`, `LOWBIT`) |
| Geometry | 2 cores, tile 32×32×32, SIMD-K=16, LANES-N=16, DMA 256-bit, 128 KiB arena/core |
| Device memory | 2 GiB device-local VRAM (DDR4-2666, 32-bit, 2× MT40A512M16LY-075) |
| Dtypes | INT8, UINT8, INT4, UINT4 |
| Live hardware config ID | `0x90854495` (matches offline computation from the 220M build directory) |
| Driver | `litenpu_npu.ko` (`litenpu_npu`, ABI v3), device URI `npu://0` |

The FPGA image was already loaded on the card during this benchmark session
(not re-flashed here). Live `hw_info` confirms the 220 MHz FULL configuration:
`npu_clk_hz=220000000`, `sys_clk_hz=100000000`, `feature_mask=0x0F`,
`num_cores=2`, `tile=32x32x32`, `vram_bytes=2147483648`,
`hw_config_id=0x90854495`. The benchmark used the plugin and runtime built
alongside that bitstream:
`build/demo_pcie_mig_xcku5p_16_2_FULL_220M/liblitenpu_ort.so` + `liblitenpu.so`.

### 2.2 Host and LLM stack

| Item | Value |
|---|---|
| Host CPU | AMD Ryzen 9 3900X (12 cores / 24 threads) |
| Python | 3.11.18 (LiteX conda environment) |
| ONNX Runtime | 1.32.0 (`onnxruntime`, CPUExecutionProvider + LiteNPU custom op) |
| LLM backend | `ort` (`--backend ort`, `--ep custom_op`), temperature 0 |
| LLM server | `software/llm/serve_llm.py` (OpenAI-compatible HTTP/SSE) |
| ORT intra-op threads | default `min(4, cpu_count)` = 4 |
| KV prefix cache | disabled for benchmark (`--max-kv-slots 0`) to measure fresh prefill/decode |
| Export defaults | `--prefill-m 32 --workers 4`, 2-core `llm_decoder` parallel profile |
| HF exports | default `--block-size 32`, `--lm-head-dtype fp16` (host fp16 LM head) |
| ONNX exports | `onnx-community/*` q4f16 source, `--lm-head-dtype keep` (existing host head retained) |

## 3. Models and Bundles

All bundles were exported for the 220M FULL build and run with 2-core
`llm_decoder` sharding. `cpu_fb` is `total_cpu_fallback_steps`; `startup` is
server process start + model load until `/health` is ready.

| Model | Source / export | Arch | L / H / V | Block | LM head | HW steps | Est. 1x VRAM (MiB) | Allocated VRAM (MiB) | Startup (s) | cpu_fb |
|---|---|---|---|---:|---|---:|---:|---:|---:|---:|
| `HuggingFaceTB/SmolLM2-135M-Instruct` | HF SafeTensors (`HuggingFaceTB/SmolLM2-135M-Instruct`) | llama | 30 / 576 / 49152 | 32 | fp16 | 540 | 58.7 | 61.2 | 1.51 | 0 |
| `onnx-community/gemma-3-270m-it-ONNX` | ONNX q4f16 (`onnx-community/gemma-3-270m-it-ONNX`) | gemma3_text | 18 / 640 / 262144 | 32 | keep | 324 | 55.2 | 56.5 | 2.76 | 0 |
| `onnx-community/Qwen2.5-0.5B-Instruct-ONNX` | ONNX q4f16 (`onnx-community/Qwen2.5-0.5B-Instruct-ONNX`) | qwen2 | 24 / 896 / 151936 | 32 | keep | 432 | 195.4 | 198.6 | 6.01 | 0 |
| `Qwen/Qwen3-0.6B` | HF SafeTensors (`Qwen/Qwen3-0.6B`) | qwen3 | 28 / 1024 / 151936 | 32 | fp16 | 476 | 240.2 | 242.5 | 5.26 | 0 |
| `Qwen/Qwen3.5-0.8B` | HF SafeTensors (`Qwen/Qwen3.5-0.8B`) | qwen3_5 | 24 / 1024 / 248320 | 32 | fp16 | 414 | 271.2 | 273.5 | 7.01 | 0 |
| `unsloth/Llama-3.2-1B-Instruct` | HF SafeTensors (`unsloth/Llama-3.2-1B-Instruct`) | llama | 16 / 2048 / 128256 | 32 | fp16 | 288 | 526.3 | 528.3 | 16.54 | 0 |
| `onnx-community/DeepSeek-R1-Distill-Qwen-1.5B-ONNX` | ONNX q4f16 (`onnx-community/DeepSeek-R1-Distill-Qwen-1.5B-ONNX`) | qwen2 | 28 / 1536 / 151936 | 32 | keep | 504 | 710.2 | 714.6 | 9.52 | 0 |
| `Qwen/Qwen3.5-2B` | HF SafeTensors (`Qwen/Qwen3.5-2B`) | qwen3_5 | 24 / 2048 / 248320 | 32 | fp16 | 414 | 742.3 | 745.1 | 13.03 | 0 |

Exported bundle directories:

- `build/llm_models/smollm2_135m_bundle`
- `build/llm_models/gemma3_270m_bundle`
- `build/llm_models/qwen2.5_0.5b_bundle`
- `build/llm_models/qwen3_0.6b_bundle`
- `build/llm_models/qwen35_0.8b_hf_bundle`
- `build/llm_models/llama3.2_1b_bundle`
- `build/llm_models/deepseek_r1_distill_qwen_1.5b_bundle`
- `build/llm_models/qwen35_2b_bundle`

### 3.1 Supported-scope limits (models not included)

- **LFM2 / LFM2.5:** `--from-hf` rejects `layer_types=['conv']` (only
  `full_attention` / `linear_attention` are supported); no LFM2 model adapter;
  `onnx-community/LFM2.5-230M-ONNX` is not available on ModelScope.
- **Gemma 4:** `--from-hf` rejects the Gemma architecture; existing Gemma
  adapters cover Gemma 2/3. Gemma-3-270M-it was tested via ONNX instead.
- **SmolLM3:** `smollm3` uses `no_rope_layers` (NoPE) not modeled by the
  exporter and is not in the supported adapter matrix.
- **Phi-4-mini (3.8B):** `--from-hf` rejects `sliding_window=262144`; no
  matching adapter; model/head also exceeds the 2 GiB VRAM budget.
- **Qwen3.5-4B:** architecture is supported by the exporter, but 4-bit
  decoder weights plus host/runtime overhead approach/exceed the 2 GiB
  device VRAM budget and the export needs ~15 GB of disk.
- **MoE models:** `--from-hf` rejects MoE architectures and they exceed the
  2 GiB VRAM budget.

## 4. Benchmark Methodology

### 4.1 Tool

`bench/onnx_llm/` generalizes the LLM benchmark over any compiled LiteNPU
bundle. It starts one ephemeral `serve_llm.py` per `--bundle-dir` (or
attaches to an existing `--endpoint`) and runs the selected suites over the
OpenAI HTTP/SSE API.

```sh
python3 bench/onnx_llm/cli.py \
  --bundle-dir build/llm_models/qwen35_0.8b_hf_bundle \
  --hw-dir build/demo_pcie_mig_xcku5p_16_2_FULL_220M \
  --uri npu://0 \
  --out-dir build/llm_benchmark/final
```

Each `--bundle-dir` is repeatable for multi-model runs. Defaults:
temperature 0, fresh KV cache (`--max-kv-slots 0`), 4 ORT intra-op threads,
`--api chat`, prefix/chat template applied by the detected model adapter.

### 4.2 Suites and metrics

1. **Prefill (`prefill`)**: requests with `max_tokens=1` at target prompt
   lengths `{64,128,256,512,1024,1600}`. Prompt token counts are calibrated
   using the bundle tokenizer minus measured chat-template overhead; exact
   actual `usage.prompt_tokens` are used. Linear fit: `total_s = intercept +
   slope * prompt_tokens`; `prefill_tok_per_s = 1/slope`; `ms_per_token =
   1000*slope`. The `Prefill@512` column is the measured effective tok/s at
   the target-512 row (`prompt_tokens / total_s`).
2. **Decode (`decode`)**: fixed ~40-token prompt (+ continuation suffix,
   actual 58–73 prompt tokens depending on template) with
   `max_tokens={64,128,256,512}`. Linear fit: `total_s = intercept + slope *
   completion_tokens`; `decode_tok_per_s = 1/slope`; `ms/token = 1000*slope`.
   If a model finishes early (EOS), the actual generated completion count is
   used and an anchor row is added if needed to keep the fit defined.
3. **512p+64 reference (`reference`)**: one ~512-token prompt prefill with
   `max_tokens=1`, then a streaming request with the same prompt size and
   `max_tokens=64`. Reports prefill tok/s, TTFT, decode window, and
   `decode_tok_per_s = (completion_tokens-1)/(total_s-ttft_s)`.
4. **Streaming TTFT (`stream_ttft`)**: two fixed chat prompts streamed with
   `max_tokens=64`; observes first non-empty content chunk as TTFT, total
   wall time, chunks, and decode tok/s over the post-TTFT window.
5. **Concurrency (`concurrency`)**: N concurrent sync requests
   (`N={1,2,4}`) with 48 completion tokens each; reports wall time, request
   latency min/mean/max, aggregate tok/s, and per-request tok/s.

All request prompts include a short hash prefix piece so distinct prompts
do not share long prefixes; KV prefix caching is disabled so every measured
prefill is a fresh prefill.

### 4.3 Fit caveats

- Prefill/decode fits are linear approximations. For small models the
  prefill fit can have a small negative intercept because fixed per-request
  overhead is small relative to noise and long-context host attention grows
  slightly; `Prefill@512` reports the direct 512-token measurement.
- Decode fit slopes average over growing context (prompt + generated
  tokens), so the fit can be slower than a short-context chat measurement.
  The 512p+64 reference directly reports decode speed after a ~512-token
  context.
- Some models emit EOS before `max_tokens` (see §4.5 notes); fits use actual
  completion counts and rows record `finish_reason=stop`.

## 5. Detailed Results

### 5.1 Prefill rows

| Model | Target | Prompt tokens | Total (s) | Effective tok/s | Cached tokens |
|---|---:|---:|---:|---:|---:|
| `HuggingFaceTB/SmolLM2-135M-Instruct` | 64 | 64 | 0.199 | 321.7 | 0 |
| `HuggingFaceTB/SmolLM2-135M-Instruct` | 128 | 139 | 0.475 | 292.8 | 0 |
| `HuggingFaceTB/SmolLM2-135M-Instruct` | 256 | 266 | 0.871 | 305.6 | 0 |
| `HuggingFaceTB/SmolLM2-135M-Instruct` | 512 | 520 | 1.668 | 311.7 | 0 |
| `HuggingFaceTB/SmolLM2-135M-Instruct` | 1024 | 1033 | 3.562 | 290.0 | 0 |
| `HuggingFaceTB/SmolLM2-135M-Instruct` | 1600 | 1610 | 5.906 | 272.6 | 0 |
| `onnx-community/gemma-3-270m-it-ONNX` | 64 | 64 | 0.197 | 325.7 | 0 |
| `onnx-community/gemma-3-270m-it-ONNX` | 128 | 138 | 0.416 | 331.7 | 0 |
| `onnx-community/gemma-3-270m-it-ONNX` | 256 | 262 | 0.743 | 352.4 | 0 |
| `onnx-community/gemma-3-270m-it-ONNX` | 512 | 521 | 1.499 | 347.5 | 0 |
| `onnx-community/gemma-3-270m-it-ONNX` | 1024 | 1034 | 2.884 | 358.5 | 0 |
| `onnx-community/gemma-3-270m-it-ONNX` | 1600 | 1610 | 4.727 | 340.6 | 0 |
| `onnx-community/Qwen2.5-0.5B-Instruct-ONNX` | 64 | 64 | 0.614 | 104.2 | 0 |
| `onnx-community/Qwen2.5-0.5B-Instruct-ONNX` | 128 | 138 | 1.266 | 109.0 | 0 |
| `onnx-community/Qwen2.5-0.5B-Instruct-ONNX` | 256 | 265 | 2.217 | 119.6 | 0 |
| `onnx-community/Qwen2.5-0.5B-Instruct-ONNX` | 512 | 519 | 4.355 | 119.2 | 0 |
| `onnx-community/Qwen2.5-0.5B-Instruct-ONNX` | 1024 | 1034 | 9.085 | 113.8 | 0 |
| `onnx-community/Qwen2.5-0.5B-Instruct-ONNX` | 1600 | 1611 | 15.520 | 103.8 | 0 |
| `Qwen/Qwen3-0.6B` | 64 | 64 | 0.602 | 106.3 | 0 |
| `Qwen/Qwen3-0.6B` | 128 | 137 | 1.383 | 99.1 | 0 |
| `Qwen/Qwen3-0.6B` | 256 | 266 | 2.492 | 106.7 | 0 |
| `Qwen/Qwen3-0.6B` | 512 | 521 | 4.823 | 108.0 | 0 |
| `Qwen/Qwen3-0.6B` | 1024 | 1033 | 9.906 | 104.3 | 0 |
| `Qwen/Qwen3-0.6B` | 1600 | 1610 | 16.271 | 98.9 | 0 |
| `Qwen/Qwen3.5-0.8B` | 64 | 64 | 0.722 | 88.6 | 0 |
| `Qwen/Qwen3.5-0.8B` | 128 | 138 | 1.598 | 86.3 | 0 |
| `Qwen/Qwen3.5-0.8B` | 256 | 265 | 2.838 | 93.4 | 0 |
| `Qwen/Qwen3.5-0.8B` | 512 | 518 | 5.341 | 97.0 | 0 |
| `Qwen/Qwen3.5-0.8B` | 1024 | 1033 | 10.493 | 98.4 | 0 |
| `Qwen/Qwen3.5-0.8B` | 1600 | 1608 | 16.437 | 97.8 | 0 |
| `unsloth/Llama-3.2-1B-Instruct` | 64 | 64 | 1.170 | 54.7 | 0 |
| `unsloth/Llama-3.2-1B-Instruct` | 128 | 135 | 2.904 | 46.5 | 0 |
| `unsloth/Llama-3.2-1B-Instruct` | 256 | 263 | 4.918 | 53.5 | 0 |
| `unsloth/Llama-3.2-1B-Instruct` | 512 | 519 | 9.557 | 54.3 | 0 |
| `unsloth/Llama-3.2-1B-Instruct` | 1024 | 1033 | 19.632 | 52.6 | 0 |
| `unsloth/Llama-3.2-1B-Instruct` | 1600 | 1608 | 29.695 | 54.2 | 0 |
| `onnx-community/DeepSeek-R1-Distill-Qwen-1.5B-ONNX` | 64 | 73 | 2.242 | 32.6 | 0 |
| `onnx-community/DeepSeek-R1-Distill-Qwen-1.5B-ONNX` | 128 | 138 | 3.737 | 36.9 | 0 |
| `onnx-community/DeepSeek-R1-Distill-Qwen-1.5B-ONNX` | 256 | 261 | 6.738 | 38.7 | 0 |
| `onnx-community/DeepSeek-R1-Distill-Qwen-1.5B-ONNX` | 512 | 520 | 12.895 | 40.3 | 0 |
| `onnx-community/DeepSeek-R1-Distill-Qwen-1.5B-ONNX` | 1024 | 1034 | 25.419 | 40.7 | 0 |
| `onnx-community/DeepSeek-R1-Distill-Qwen-1.5B-ONNX` | 1600 | 1612 | 39.841 | 40.5 | 0 |
| `Qwen/Qwen3.5-2B` | 64 | 64 | 1.626 | 39.3 | 0 |
| `Qwen/Qwen3.5-2B` | 128 | 137 | 3.843 | 35.7 | 0 |
| `Qwen/Qwen3.5-2B` | 256 | 264 | 6.863 | 38.5 | 0 |
| `Qwen/Qwen3.5-2B` | 512 | 519 | 12.980 | 40.0 | 0 |
| `Qwen/Qwen3.5-2B` | 1024 | 1033 | 25.321 | 40.8 | 0 |
| `Qwen/Qwen3.5-2B` | 1600 | 1609 | 39.207 | 41.0 | 0 |

### 5.2 Decode rows

| Model | Max tokens | Completion tokens | Total (s) | E2E tok/s | Finish | Cached tokens |
|---|---:|---:|---:|---:|---|---:|
| `HuggingFaceTB/SmolLM2-135M-Instruct` | 64 | 64 | 3.038 | 21.07 | length | 0 |
| `HuggingFaceTB/SmolLM2-135M-Instruct` | 128 | 128 | 6.035 | 21.21 | length | 0 |
| `HuggingFaceTB/SmolLM2-135M-Instruct` | 256 | 256 | 12.564 | 20.38 | length | 0 |
| `HuggingFaceTB/SmolLM2-135M-Instruct` | 512 | 512 | 25.872 | 19.79 | length | 0 |
| `onnx-community/gemma-3-270m-it-ONNX` | 64 | 64 | 2.502 | 25.58 | length | 0 |
| `onnx-community/gemma-3-270m-it-ONNX` | 128 | 128 | 4.884 | 26.21 | length | 0 |
| `onnx-community/gemma-3-270m-it-ONNX` | 256 | 256 | 10.092 | 25.37 | length | 0 |
| `onnx-community/gemma-3-270m-it-ONNX` | 512 | 512 | 21.623 | 23.68 | length | 0 |
| `onnx-community/Qwen2.5-0.5B-Instruct-ONNX` | 64 | 64 | 7.306 | 8.76 | length | 0 |
| `onnx-community/Qwen2.5-0.5B-Instruct-ONNX` | 128 | 128 | 13.767 | 9.30 | length | 0 |
| `onnx-community/Qwen2.5-0.5B-Instruct-ONNX` | 256 | 256 | 25.919 | 9.88 | length | 0 |
| `onnx-community/Qwen2.5-0.5B-Instruct-ONNX` | 512 | 512 | 49.907 | 10.26 | length | 0 |
| `Qwen/Qwen3-0.6B` | 64 | 64 | 6.641 | 9.64 | length | 0 |
| `Qwen/Qwen3-0.6B` | 128 | 128 | 12.915 | 9.91 | length | 0 |
| `Qwen/Qwen3-0.6B` | 256 | 250 | 25.560 | 9.78 | stop | 0 |
| `Qwen/Qwen3-0.6B` | 512 | 250 | 25.648 | 9.75 | stop | 0 |
| `Qwen/Qwen3.5-0.8B` | 64 | 64 | 8.183 | 7.82 | length | 0 |
| `Qwen/Qwen3.5-0.8B` | 128 | 128 | 16.449 | 7.78 | length | 0 |
| `Qwen/Qwen3.5-0.8B` | 256 | 256 | 31.897 | 8.03 | length | 0 |
| `Qwen/Qwen3.5-0.8B` | 512 | 512 | 65.709 | 7.79 | length | 0 |
| `unsloth/Llama-3.2-1B-Instruct` | 64 | 64 | 12.014 | 5.33 | length | 0 |
| `unsloth/Llama-3.2-1B-Instruct` | 128 | 128 | 24.075 | 5.32 | length | 0 |
| `unsloth/Llama-3.2-1B-Instruct` | 256 | 256 | 46.035 | 5.56 | length | 0 |
| `unsloth/Llama-3.2-1B-Instruct` | 512 | 423 | 76.095 | 5.56 | stop | 0 |
| `onnx-community/DeepSeek-R1-Distill-Qwen-1.5B-ONNX` | 64 | 64 | 13.501 | 4.74 | length | 0 |
| `onnx-community/DeepSeek-R1-Distill-Qwen-1.5B-ONNX` | 128 | 128 | 26.887 | 4.76 | length | 0 |
| `onnx-community/DeepSeek-R1-Distill-Qwen-1.5B-ONNX` | 256 | 256 | 52.035 | 4.92 | length | 0 |
| `onnx-community/DeepSeek-R1-Distill-Qwen-1.5B-ONNX` | 512 | 512 | 106.373 | 4.81 | length | 0 |
| `Qwen/Qwen3.5-2B` | 64 | 64 | 16.484 | 3.88 | length | 0 |
| `Qwen/Qwen3.5-2B` | 128 | 128 | 31.581 | 4.05 | length | 0 |
| `Qwen/Qwen3.5-2B` | 256 | 256 | 62.547 | 4.09 | length | 0 |
| `Qwen/Qwen3.5-2B` | 512 | 512 | 127.873 | 4.00 | length | 0 |

### 5.3 512-token prefill / 64-token decode reference

| Model | Prompt tokens | Prefill (s) | Prefill tok/s | Ref decode tokens | Ref decode (s) | Ref decode tok/s | Ref decode E2E tok/s | Finish |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `HuggingFaceTB/SmolLM2-135M-Instruct` | 521 | 1.659 | 314.0 | 64 | 3.260 | 19.32 | 12.78 | length |
| `onnx-community/gemma-3-270m-it-ONNX` | 522 | 1.408 | 370.7 | 64 | 2.597 | 24.26 | 14.94 | length |
| `onnx-community/Qwen2.5-0.5B-Instruct-ONNX` | 520 | 4.180 | 124.4 | 64 | 6.534 | 9.64 | 5.92 | length |
| `Qwen/Qwen3-0.6B` | 522 | 4.815 | 108.4 | 59 | 6.782 | 8.55 | 4.99 | stop |
| `Qwen/Qwen3.5-0.8B` | 522 | 5.440 | 96.0 | 64 | 7.783 | 8.09 | 4.74 | length |
| `unsloth/Llama-3.2-1B-Instruct` | 518 | 9.393 | 55.1 | 64 | 10.736 | 5.87 | 3.10 | length |
| `onnx-community/DeepSeek-R1-Distill-Qwen-1.5B-ONNX` | 519 | 12.876 | 40.3 | 64 | 12.379 | 5.09 | 2.39 | length |
| `Qwen/Qwen3.5-2B` | 522 | 13.054 | 40.0 | 64 | 15.503 | 4.06 | 2.23 | length |

### 5.4 Streaming TTFT

| Model | Case | Prompt tokens | Completion tokens | TTFT (s) | Total (s) | Decode tok/s | Chunks |
|---|---|---:|---:|---:|---:|---:|---:|
| `HuggingFaceTB/SmolLM2-135M-Instruct` | short_essay_en(~30 tok) | 20 | 64 | 0.234 | 2.907 | 23.94 | 62 |
| `HuggingFaceTB/SmolLM2-135M-Instruct` | short_count(~53 tok) | 25 | 64 | 0.591 | 2.913 | 27.56 | 54 |
| `onnx-community/gemma-3-270m-it-ONNX` | short_essay_en(~30 tok) | 19 | 64 | 0.231 | 2.653 | 26.43 | 61 |
| `onnx-community/gemma-3-270m-it-ONNX` | short_count(~53 tok) | 25 | 64 | 0.274 | 2.410 | 29.96 | 62 |
| `onnx-community/Qwen2.5-0.5B-Instruct-ONNX` | short_essay_en(~30 tok) | 19 | 31 | 0.545 | 3.137 | 11.96 | 29 |
| `onnx-community/Qwen2.5-0.5B-Instruct-ONNX` | short_count(~53 tok) | 24 | 8 | 0.452 | 0.987 | 14.93 | 7 |
| `Qwen/Qwen3-0.6B` | short_essay_en(~30 tok) | 23 | 45 | 0.564 | 4.511 | 11.40 | 43 |
| `Qwen/Qwen3-0.6B` | short_count(~53 tok) | 28 | 64 | 1.318 | 6.266 | 12.93 | 54 |
| `Qwen/Qwen3.5-0.8B` | short_essay_en(~30 tok) | 23 | 61 | 0.755 | 7.810 | 8.65 | 59 |
| `Qwen/Qwen3.5-0.8B` | short_count(~53 tok) | 28 | 42 | 0.885 | 5.498 | 9.11 | 39 |
| `unsloth/Llama-3.2-1B-Instruct` | short_essay_en(~30 tok) | 22 | 64 | 1.259 | 11.145 | 6.47 | 61 |
| `unsloth/Llama-3.2-1B-Instruct` | short_count(~53 tok) | 27 | 63 | 1.276 | 11.303 | 6.28 | 60 |
| `onnx-community/DeepSeek-R1-Distill-Qwen-1.5B-ONNX` | short_essay_en(~30 tok) | 14 | 64 | 2.038 | 12.547 | 6.09 | 58 |
| `onnx-community/DeepSeek-R1-Distill-Qwen-1.5B-ONNX` | short_count(~53 tok) | 19 | 64 | 2.055 | 12.568 | 6.09 | 58 |
| `Qwen/Qwen3.5-2B` | short_essay_en(~30 tok) | 23 | 41 | 2.016 | 10.447 | 4.86 | 37 |
| `Qwen/Qwen3.5-2B` | short_count(~53 tok) | 28 | 42 | 1.772 | 10.652 | 4.73 | 39 |

### 5.5 Concurrency

| Model | Concurrency | Wall (s) | Requests OK | Completion tokens | Aggregate tok/s | Latency mean (s) | Single-request tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| `HuggingFaceTB/SmolLM2-135M-Instruct` | 1 | 2.306 | 1 | 48 | 20.81 | 2.306 | 20.82 |
| `HuggingFaceTB/SmolLM2-135M-Instruct` | 2 | 5.328 | 2 | 96 | 18.02 | 4.084 | 12.95 |
| `HuggingFaceTB/SmolLM2-135M-Instruct` | 4 | 9.283 | 4 | 192 | 20.68 | 5.859 | 10.52 |
| `onnx-community/gemma-3-270m-it-ONNX` | 1 | 2.260 | 1 | 48 | 21.24 | 2.259 | 21.25 |
| `onnx-community/gemma-3-270m-it-ONNX` | 2 | 3.736 | 2 | 96 | 25.70 | 2.803 | 19.26 |
| `onnx-community/gemma-3-270m-it-ONNX` | 4 | 7.556 | 4 | 192 | 25.41 | 4.683 | 13.40 |
| `onnx-community/Qwen2.5-0.5B-Instruct-ONNX` | 1 | 4.874 | 1 | 48 | 9.85 | 4.874 | 9.85 |
| `onnx-community/Qwen2.5-0.5B-Instruct-ONNX` | 2 | 9.776 | 2 | 96 | 9.82 | 7.322 | 7.39 |
| `onnx-community/Qwen2.5-0.5B-Instruct-ONNX` | 4 | 19.491 | 4 | 191 | 9.80 | 12.168 | 5.13 |
| `Qwen/Qwen3-0.6B` | 1 | 5.013 | 1 | 48 | 9.57 | 5.013 | 9.58 |
| `Qwen/Qwen3-0.6B` | 2 | 10.002 | 2 | 96 | 9.60 | 7.500 | 7.20 |
| `Qwen/Qwen3-0.6B` | 4 | 20.109 | 4 | 192 | 9.55 | 12.561 | 4.98 |
| `Qwen/Qwen3.5-0.8B` | 1 | 6.300 | 1 | 48 | 7.62 | 6.299 | 7.62 |
| `Qwen/Qwen3.5-0.8B` | 2 | 12.475 | 2 | 96 | 7.70 | 9.345 | 5.79 |
| `Qwen/Qwen3.5-0.8B` | 4 | 24.786 | 4 | 192 | 7.75 | 15.482 | 4.03 |
| `unsloth/Llama-3.2-1B-Instruct` | 1 | 9.713 | 1 | 48 | 4.94 | 9.713 | 4.94 |
| `unsloth/Llama-3.2-1B-Instruct` | 2 | 18.582 | 2 | 96 | 5.17 | 13.974 | 3.85 |
| `unsloth/Llama-3.2-1B-Instruct` | 4 | 37.367 | 4 | 192 | 5.14 | 23.175 | 2.70 |
| `onnx-community/DeepSeek-R1-Distill-Qwen-1.5B-ONNX` | 1 | 10.955 | 1 | 48 | 4.38 | 10.955 | 4.38 |
| `onnx-community/DeepSeek-R1-Distill-Qwen-1.5B-ONNX` | 2 | 21.058 | 2 | 96 | 4.56 | 15.847 | 3.40 |
| `onnx-community/DeepSeek-R1-Distill-Qwen-1.5B-ONNX` | 4 | 42.095 | 4 | 192 | 4.56 | 26.289 | 2.38 |
| `Qwen/Qwen3.5-2B` | 1 | 12.727 | 1 | 48 | 3.77 | 12.726 | 3.77 |
| `Qwen/Qwen3.5-2B` | 2 | 25.520 | 2 | 96 | 3.76 | 19.175 | 2.81 |
| `Qwen/Qwen3.5-2B` | 4 | 52.582 | 4 | 192 | 3.65 | 32.338 | 1.96 |

### 5.6 Per-model notes

- **SmolLM2-135M-Instruct**: decode rows all reach 512 tokens. Prefill fit
  is 272.8 tok/s; the positive-slope context effect is small.
- **Gemma-3-270M-it (ONNX)**: fastest small model; decode fit 23.29 tok/s,
  512p+64 24.26 tok/s, prefill@512 347.5 tok/s. ONNX rewrite keeps the
  host LM head (`lm_head_dtype=keep`).
- **Qwen2.5-0.5B-Instruct (ONNX)**: decode fit 10.55 tok/s; stream TTFT cases
  stopped early at 31 and 8 completion tokens (`finish_reason=stop`), so the
  stream decode rates use actual generated counts.
- **Qwen3-0.6B**: decode 256/512 rows hit EOS at 250 tokens (`stop`);
  reference decode generated 59/64 tokens (`stop`). Fit uses actual counts
  (9.77 tok/s fit, 8.55 tok/s at 512p+64).
- **Qwen3.5-0.8B**: decode fit 7.80 tok/s (128.2 ms/token), 512p+64
  8.09 tok/s. See §6 for detailed investigation and the legacy-result
  discrepancy.
- **Llama-3.2-1B-Instruct**: decode 512 row stopped at 423 tokens (`stop`);
  fit 5.63 tok/s, 512p+64 5.87 tok/s, prefill 54.3 tok/s.
- **DeepSeek-R1-Distill-Qwen-1.5B (ONNX)**: all rows reach requested lengths;
  decode fit 4.83 tok/s, 512p+64 5.09 tok/s, prefill 40.3 tok/s.
- **Qwen3.5-2B**: measured 11:31–11:39 while background Vivado builds were
  active; prefill 40.0 tok/s, decode fit 4.01 tok/s, 512p+64 4.06 tok/s.
  Stream cases finished early at 41/42 tokens (`stop`). These values are
  conservative relative to an idle host.

## 6. Qwen3.5-0.8B Decode Analysis

### 6.1 Current clean measurement

With the command-default export (`--from-hf Qwen/Qwen3.5-0.8B
--out-dir build/llm_models/qwen35_0.8b_hf_bundle --prefill-m 32 --workers 4`),
the current 220 MHz FULL bundle (manifest mtime 08:38) measures:

- Prefill fit: **98.89 tok/s**; Prefill@512: **97.0 tok/s**
- Decode fit: **7.80 tok/s** (`128.23 ms/token`, R²=0.9996)
- 512-token prefill + 64-token decode reference: **8.09 tok/s**
- Short-context chat check (36 prompt -> 24 generated, no-stream):
  **~116.5 ms/token = 8.58 tok/s**
- Server load/startup: 7.0 s; allocated VRAM 273.54 MiB; `failed_jobs=0`

### 6.2 Relation to the legacy `build/llm_bench_results.json` 9.12 tok/s

The legacy file `build/llm_bench_results.json` (mtime 08:24:59, measurement
timestamp 08:21:41) reports decode fit 9.12 tok/s. It is **not directly
comparable** to the current 220M bundle:

- The current `build/llm_models/qwen35_0.8b_hf_bundle/llm_manifest.json` has
  mtime **08:38:52**, i.e. it was regenerated **after** the legacy result.
- The legacy benchmark hit an older long-running server process from an
  earlier configuration: its launch command used the **200M build plugin**
  (`build/demo_pcie_mig_xcku5p_16_2_FULL_200M/liblitenpu_ort.so`),
  `--max-kv-slots 32`, and an older bundle directory (an earlier export had
  even targeted `..._VIT_200M`).
- Prefill matches between legacy and current runs (legacy 100.12 tok/s vs
  current 98.89 tok/s), confirming the 220 MHz NPU path is healthy; the
  difference is in the per-token decode path/bundle/server state.
- Older long-lived server model state cannot be reproduced from the current
  files; the current reproducible measurement is 7.80 tok/s (fit) / 8.09
  tok/s (512p+64).

### 6.3 Decode path cost breakdown

- Exported bundle: 96 islands; manifest shards sum to **192** per-token
  shard submissions (2 cores, `llm_decoder` profile). Every token crosses
  host ORT nodes between islands (RMSNorm, RoPE, gated attention/GDN
  recurrence, SwiGLU, residual add) and triggers host/device synchronization
  around each island/shard group.
- Host LM head: default HF export uses `lm_head_dtype=fp16`; Qwen3.5-0.8B
  has vocab 248,320 × hidden 1,024, i.e. **~508.6 MB** of host fp16 LM-head
  weights read/executed per token (`model.onnx.data` is ~1.09 GB total).
- Context growth: the decode fit slope averages over generated context up to
  ~512 tokens, so host attention costs make the fit slower (128.2 ms/token)
  than short-context chat (~116.5 ms/token).
- Host CPU load: background Vivado builds reduce host ORT throughput. Under
  that load, retests of the same clean bundle measured 7.48 tok/s fit /
  6.75 tok/s reference; prefill reference dropped from 96.0 to 82.9 tok/s.

### 6.4 Bundle-variant probes (under background host load)

These runs were made while unrelated Vivado builds were active on the host,
so they are **not a clean A/B comparison**; they are recorded as preliminary
data and for reproducibility:

| Bundle variant | Prefill ref (tok/s) | Decode fit (tok/s) | Decode 512p+64 (tok/s) | Notes |
|---|---:|---:|---:|---|
| `qwen35_0.8b_hf_bundle` (bs32, fp16 head) — **clean idle run** | 95.95 | 7.80 | 8.09 | 10:50 baseline |
| `qwen35_0.8b_hf_bundle` (bs32, fp16 head) — loaded host | 82.85 | 7.48 | 6.75 | 11:50 retest |
| `qwen35_0.8b_hf_bundle_bs128` (bs128, fp16 head) — loaded host | 78.88 | 7.78 | 7.96 | 12:14 retest |
| `qwen35_0.8b_hf_bundle_w4head` (bs32, w4 offloaded head) — loaded host | 59.64 | 6.51 | 6.20 | 12:19 retest |
| `build/live_hw_bundles/qwen35_opt_2c_bs128_onchip_mtier` (bs128, keep head) — loaded host | n/a | 6.99 (64–256 rows) | n/a | 12:25 retest |

Because the background load varies (prefill reference spans 59.6–95.95
tok/s), no firm conclusion about `block_size=128` or `w4` LM-head offload
should be drawn from the loaded-host rows. The variants are already
exported under `build/llm_models/qwen35_0.8b_hf_bundle_bs128/` and
`build/llm_models/qwen35_0.8b_hf_bundle_w4head/` for a clean idle-host A/B
rerun.

### 6.5 Immediate improvement directions (no code changes in this report)

- Re-run `--block-size 128`, `--lm-head-dtype w4`, and alternative graph
  variants on an idle host to establish a clean decode ranking.
- Reduce per-token host/device boundaries: fewer islands/shards, fuse
  projections and/or move GDN/attention/RoPE/SwiGLU/subgraph pieces into
  device packages; reduce per-island job submissions.
- Reduce host LM-head cost (pure-HW w4 head or smaller/always-greedy path) and
  measure its end-to-end effect without background CPU load.
- Keep serving KV prefix cache disabled only for fresh-prefill benchmarks;
  evaluate cache re-use separately for multi-turn serving.

## 7. Reproducibility

### 7.1 Export commands

```sh
# HF SafeTensors -> W4A8 bundle (default block_size=32, lm_head=fp16)
python3 software/llm/export_llm.py \
  --from-hf Qwen/Qwen3.5-0.8B \
  --hw-dir build/demo_pcie_mig_xcku5p_16_2_FULL_220M \
  --out-dir build/llm_models/qwen35_0.8b_hf_bundle \
  --prefill-m 32 --workers 4

# ONNX rewrite source example (Qwen2.5-0.5B)
python3 software/llm/export_llm.py \
  --from-onnx onnx-community/Qwen2.5-0.5B-Instruct-ONNX \
  --onnx-subpath onnx/model_q4f16.onnx \
  --hw-dir build/demo_pcie_mig_xcku5p_16_2_FULL_220M \
  --out-dir build/llm_models/qwen2.5_0.5b_bundle \
  --prefill-m 32 --workers 4
```

The same flags were used for all HF models (`--from-hf ... --prefill-m 32
--workers 4`) and all ONNX models (`--from-onnx ... --onnx-subpath
onnx/model_q4f16.onnx --prefill-m 32 --workers 4`).

### 7.2 Benchmark command

```sh
python3 bench/onnx_llm/cli.py \
  --bundle-dir build/llm_models/smollm2_135m_bundle \
  --bundle-dir build/llm_models/gemma3_270m_bundle \
  --bundle-dir build/llm_models/qwen2.5_0.5b_bundle \
  --bundle-dir build/llm_models/qwen3_0.6b_bundle \
  --bundle-dir build/llm_models/qwen35_0.8b_hf_bundle \
  --bundle-dir build/llm_models/llama3.2_1b_bundle \
  --bundle-dir build/llm_models/deepseek_r1_distill_qwen_1.5b_bundle \
  --bundle-dir build/llm_models/qwen35_2b_bundle \
  --hw-dir build/demo_pcie_mig_xcku5p_16_2_FULL_220M \
  --uri npu://0 \
  --out-dir build/llm_benchmark/final
```

### 7.3 Verification state

- `python3 -m unittest test.test_bench_onnx_llm` — 8 tests OK
- `python3 tools/check_layers.py` — `PASS: findings=98 baselined=98 non_baselined=0`
- `python3 -m unittest test.test_architecture_boundaries` — 10 tests OK
- `python3 -m unittest test.test_phase1_guardrails.TestPhase1Guardrails.test_06_setup_py_packages_driver_makefile_resources` — OK
- All benchmark reports: `failed_jobs=0`, `total_cpu_fallback_steps=0`

### 7.4 Artifact inventory

- Benchmark package: `bench/onnx_llm/{bench.py,cli.py,__init__.py,README.md}`
- Unit tests: `test/test_bench_onnx_llm.py`
- Packaging/doc updates: `setup.py` (`litenpu.bench.onnx_llm`), `bench/README.md`
- Summary artifacts: `build/llm_benchmark/final/all_models.json`,
  `build/llm_benchmark/final/all_models.md`,
  `build/llm_benchmark/llm_bench_summary.json` / `.md`,
  per-model JSON and server logs under `build/llm_benchmark/final/`
- Export logs: `build/llm_benchmark/export_logs/`

## 8. Build Comparison: 200 MHz LiteDRAM vs 220 MHz MIG

This section compares the two prebuilt FPGA images on the same RK-XCKU5P card:

| Property | `build/demo_pcie_xcku5p_16_2_FULL_200M` | `build/demo_pcie_mig_xcku5p_16_2_FULL_220M` |
|---|---|---|
| Target | `targets/rk_xcku5p_litenpu_pcie.py` | `targets/rk_xcku5p_litenpu_mig_pcie.py` |
| System clock | 125 MHz | 100 MHz |
| NPU clock | 200 MHz | 220 MHz |
| Cores / tile / SIMD / lanes | 2 / 32×32×32 / 16 / 16 | 2 / 32×32×32 / 16 / 16 |
| Features / dtype mask | FULL / INT8,UINT8,INT4,UINT4 | FULL / INT8,UINT8,INT4,UINT4 |
| Device memory path | LiteDRAM `USPDDRPHY`, DDR4 `1:4` (500 MHz DDR4 CK, 1000 MT/s, **4.0 GB/s peak**) | MIG DDR4-2666, 32-bit, **10.66 GB/s peak** |
| PCIe link | Gen3 x4 (`8.0 GT/s x4`) | Gen3 x4 (`8.0 GT/s x4`) |
| Live `hw_config_id` | `0xce566f62` | `0x90854495` |

The 200M image was loaded into volatile SRAM via `deploy/pcie_reload.sh`
(`--bitstream build/demo_pcie_xcku5p_16_2_FULL_200M/fpga.bit --bdf
0000:07:00.0 --cable ft2232 --settle-sec 25`, no flash write). Its Boot ROM
needs ~30 s for DDR4 initialization/self-test, after which the driver binds and
`litenpu_diag` reports `npu_clk_hz=200000000`, `sys_clk_hz=125000000`,
`feature_mask=0x0F`, 2 cores, 32×32×32, 2 GiB VRAM. All 8 bundles exported for
the 220M build are geometry-compatible with the 200M build and ran successfully
(`failed_jobs=0`, `total_cpu_fallback_steps=0`). After the 200M benchmark the
220M MIG image was restored and verified (`npu_clk_hz=220000000`,
`sys_clk_hz=100000000`, live `hw_config_id=0x90854495`).

The full same 8-model benchmark was run on the 200M image (`build/llm_benchmark/200m/`):

| Model | Prefill fit 220M → 200M (ratio) | Prefill@512 220M → 200M (ratio) | Decode fit 220M → 200M (ratio) | 512p+64 decode 220M → 200M (ratio) |
|---|---:|---:|---:|---:|
| SmolLM2-135M-Instruct | 272.8 → 210.5 (0.77×) | 311.7 → 230.5 (0.74×) | 19.54 → 16.30 (0.83×) | 19.32 → 15.88 (0.82×) |
| Gemma-3-270M-it | 344.7 → 242.7 (0.70×) | 347.5 → 248.9 (0.72×) | 23.29 → 19.37 (0.83×) | 24.26 → 19.66 (0.81×) |
| Qwen2.5-0.5B-Instruct | 104.8 → 60.6 (0.58×) | 119.2 → 62.2 (0.52×) | 10.55 → 7.59 (0.72×) | 9.64 → 7.57 (0.78×) |
| Qwen3-0.6B | 99.5 → 54.0 (0.54×) | 108.0 → 55.1 (0.51×) | 9.77 → 6.16 (0.63×) | 8.55 → 5.66 (0.66×) |
| Qwen3.5-0.8B | 98.9 → 50.3 (0.51×) | 97.0 → 48.4 (0.50×) | 7.80 → 5.73 (0.74×) | 8.09 → 5.85 (0.72×) |
| Llama-3.2-1B-Instruct | 54.1 → 21.1 (0.39×) | 54.3 → 20.8 (0.38×) | 5.63 → 3.64 (0.65×) | 5.87 → 3.29 (0.56×) |
| DeepSeek-R1-Distill-Qwen-1.5B | 41.0 → 16.9 (0.41×) | 40.3 → 16.4 (0.41×) | 4.83 → 2.73 (0.57×) | 5.09 → 3.00 (0.59×) |
| Qwen3.5-2B | 41.4 → 15.6 (0.38×) | 40.0 → 15.0 (0.38×) | 4.01 → 2.34 (0.58×) | 4.06 → 2.32 (0.57×) |

Additional 200M observations:
- Streaming TTFT: 0.301 s (SmolLM2-135M), 0.319 s (Gemma-3-270M), 0.870 s
  (Qwen2.5-0.5B), 1.004 s (Qwen3-0.6B), 1.203 s (Qwen3.5-0.8B), 2.620 s
  (Llama-3.2-1B), 4.240 s (DeepSeek-1.5B), 4.321 s (Qwen3.5-2B) — about
  1.3–2.1× slower than 220M.
- Concurrency C=4 aggregate throughput: 16.43 / 19.10 / 6.95 / 5.89 / 5.12 /
  3.08 / 2.40 / 1.99 tok/s for the same model order — flat versus single-stream,
  same serialization behavior, roughly 0.5–0.8× of 220M.
- Total benchmark wall time: 110.9 / 95.5 / 266.7 / 304.2 / 361.9 / 662.2 /
  854.2 / 969.3 s (vs 89.6 / 73.9 / 183.2 / 168.8 / 235.5 / 344.3 / 428.5 /
  482.1 s at 220M).

**Interpretation:** the ~10% NPU clock difference (220 vs 200 MHz) explains only
a small part. The dominant difference is the memory subsystem: the 200M
non-MIG target uses LiteDRAM `USPDDRPHY` with a 32-bit DDR4 interface at
`1:4` ratio (500 MHz CK, 1000 MT/s, 4.0 GB/s peak), whereas the 220M MIG target
uses 32-bit DDR4-2666 (10.66 GB/s peak), a 2.67× peak-bandwidth difference. For
larger models the prefill ratio (0.38–0.51×) tracks that bandwidth ratio
closely, confirming prefill/tensor streaming is memory-bandwidth-bound; decode
ratios are higher (0.56–0.83×) because the host ORT nonlinear/attention/LM-head
portion is unchanged by the memory path (small models are more host-dominated).
The 220M MIG build is therefore substantially faster for all tested models,
especially for larger models.

**Host-load caveat for the 200M run:** the 200M full benchmark ran 12:58–13:59;
the first five models finished before 13:17 (host otherwise idle). The new
LiteDRAM 16×32×2 build attempt described in §9 started around 13:17 and ran
during the later models (Llama, DeepSeek, Qwen3.5-2B), making those 200M
numbers slightly conservative; the 220M baseline itself has the same host-load
caveat noted in §1. Raw artifacts for both builds:
`build/llm_benchmark/final/` (220M) and `build/llm_benchmark/200m/` (200M).

## 9. New LiteDRAM 16×32×2 Build Attempt (Not Benchmarked)

A new LiteDRAM-based configuration was attempted after the tested 16×2 build:

- **Build directory:** `build/demo_pcie_xcku5p_16_32_2_FULL_200M`
- **Target:** `targets/rk_xcku5p_litenpu_pcie.py` (LiteDRAM `USPDDRPHY`,
  non-MIG)
- **Requested configuration:** `--sys-clk-freq 125e6 --npu-clk-freq 200e6
  --simd-k 16 --lanes-n 32 --features FULL --num-cores 2`
- **Intended change vs the tested 16×2 LiteDRAM build:** `LANES_N` doubles
  from 16 to 32, i.e. per-tile INT8 MACs/cycle doubles from 256 to 512
  (`16×32` PE array; nominal INT8 ~451 GOPS and W4A8 ~902 GOPS for 2 cores at
  200 MHz, before accounting for memory/host limits). Memory subsystem is
  unchanged: LiteDRAM DDR4 `1:4` at 125 MHz system clock = 4.0 GB/s peak.
- **Build result:** **FAILED** (`build_info.json` status `failed`, started
  13:17:58, finished 14:12:25, 3266.8 s) at Vivado `place_design` after DRC
  `UTLZ-1`:
  - LUT as Logic required: **292,917** (synthesis report: 297,826 / 216,960
    available = **137.3%** over-utilized; total CLB LUTs 304,312 = 140.3%)
  - CLB registers: 153,609 / 433,920 (35.4%)
  - Block RAM tiles: 309.5 / 480 (64.5%); URAM: 8 / 64 (12.5%)
  - DSPs: **1824 / 1824 (100%)** fully saturated
  - Timing report: `Timing constraints are not met` (synthesis-stage timing
    violations; implementation did not reach routing)
- **Availability:** no `fpga.bit`, `liblitenpu*`, `litenpu_diag`, or kernel
  module artifacts were produced (only `gateware/` and `software/` partial
  outputs). The bitstream was never loaded on the card and **no LLM benchmark
  result exists for 16×32×2**.
- **Current device state:** the tested `build/demo_pcie_mig_xcku5p_16_2_FULL_220M`
  MIG image remains loaded on `07:00.0` (`npu_clk_hz=220000000`,
  `sys_clk_hz=100000000`, live `hw_config_id=0x90854495`).

**Why it failed / what is needed next:** doubling `LANES_N` to 32 with 2 cores
almost doubles the per-core datapath area while keeping the FULL feature set;
the XCKU5P has 216,960 LUTs and 1,824 DSPs, and both are exhausted (DSP at
100%, LUT as Logic at 137%). This configuration cannot be built on this device
without reducing scope, for example: 1 core instead of 2; lower `LANES_N`
(e.g. 24) or `SIMD_K`; a leaner feature mask (e.g. LLM-only
`CORE_BASE+LOWBIT`) to remove Spatial2D/NormReduce/Transpose/DMA2D logic; or
moving more on-chip storage to URAM/BRAM. In addition, even if the compute
array were doubled, the tested 16×2 LiteDRAM memory path is only 4.0 GB/s
(see §8), so memory-bound prefill and host-bound decode would remain limited
unless the MIG DDR4-2666 path (10.66 GB/s) or further memory optimization is
used. A build attempt of this configuration should first target `<100%` LUT
and DSP utilization before benchmark qualification.
