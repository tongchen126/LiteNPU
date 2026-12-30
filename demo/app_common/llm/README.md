# LiteNPU Userspace LLM Deployment, Multi-Core Parallelism & Multi-Turn Chat Guide (`demo/app_common/llm/`)

This directory contains the zero-PyTorch **userspace W4A8 LLM toolchain and multi-turn chat demos** layered cleanly on top of LiteNPU's C ONNX Runtime adapter library (`adapters/onnxruntime/litenpu_ort_custom_op.c` -> `liblitenpu_ort.so`, op `com.litenpu::LiteNPUSubgraph`) and declarative multi-tile parallelism policy (`spec/parallel_policy.json` -> `adapters/parallel_policy.py`). It supports pretrained models from **135M to 1B+** on live FPGA PCIe hardware (`RK-XCKU5P`, 2 cores @ 200 MHz, 2 GiB VRAM) and scales cleanly to **3B–7B+** when hardware VRAM grows (e.g., 16 GiB).

### Clean Directory & File Separation

- **`spec/parallel_policy.json`**: Declarative single-source parallelism config controlling all 5 multi-core execution modes (`MULTI_STREAM`, `BATCH_SPLIT`, `ROW_STRIP`, `DAG_BRANCH`, `TENSOR_SHARD`) across `serial`, `cnn_vision`, `vit_encoder`, `mlp_dense`, and `llm_decoder` profiles.
- **`adapters/`**: Pure library/adapter code — `parallel_policy.py`, `onnxruntime/ep_partitioner.py`, and `onnxruntime/litenpu_ort_custom_op.c` (depending strictly on public `driver/include/litenpu.h` and `adapters/common/litenpu_adapter_io.h`).
- **`demo/app_common/llm/`** (strict acyclic DAG, **zero cross-imports between `ort` and `genai`**):
  - `llm_common.py`: Pure shared leaf (W4 quantization, tile-N-aligned sharding `plan_llm_w4_island_shards`, portable `genai_config.json`, telemetry, 0-ULP parity).
  - `qwen35_vision.py`: Pure leaf for Qwen3.5 image input (smart_resize/bicubic/merge-block patchify, lazy host ORT CPU vision encoder wrapper, image placeholder expansion, 3D MRoPE positions, embedding merge; zero sibling imports).
  - `chat_common.py`: Engine-neutral multi-turn chat protocol, template detection, stop-string holdback streamer, `BaseChatSession`, and REPL CLI (zero `onnxruntime` / `onnxruntime_genai` imports).
  - `export_llm_litenpu.py`: SafeTensors -> LiteNPU W4A8 bundle exporter (`--parallel-profile auto|serial|llm_decoder`).
  - `rewrite_onnx_llm_litenpu.py`: Off-the-shelf ONNX LLM -> LiteNPU W4A8 bundle rewriter (`--parallel-profile auto|serial|llm_decoder`).
  - **`run_ort_llm_litenpu.py`**: Standalone pure-`onnxruntime` single-turn runner (zero `onnxruntime-genai` dependency).
  - **`chat_ort_litenpu.py`**: Standalone pure-`onnxruntime` multi-turn incremental KV-cache chat demo.
  - **`run_genai_litenpu.py`**: Standalone `onnxruntime-genai` single-turn runner (C++ generation loop & KV-cache).
  - **`chat_genai_litenpu.py`**: Standalone `onnxruntime-genai` persistent `og.Generator` multi-turn KV-cache chat demo.

---

## 1. Architecture & Multi-Tile Parallelism Design

1. **Thin Public-ABI CustomOp (`adapters/onnxruntime/litenpu_ort_custom_op.c`)**:
   - Depends **only** on public `driver/include/litenpu.h` (including additive `litenpu_run_parallel_group()`) and `adapters/common/litenpu_adapter_io.h` (zero internal driver headers, zero kernel/UAPI modifications, zero changes to frozen C CPU fallbacks).
   - **Process-wide device registry & `1x` VRAM BO sharing**: Shares one refcounted `litenpu_device_t` across all islands and borrows byte-identical weight/epilogue BOs across `{M=1, M=32}` siblings via `litenpu_model_load_buffer_shared()`.
   - **Unified Multi-Shard + Multi-Strip Engine**: Supports `BATCH_SPLIT` (batch frames via `litenpu_context_run_batch`), `ROW_STRIP` (batched `M=32` strips with folded `>1`-row tail strip in 1 ioctl), `DAG_BRANCH` (independent multi-head branches), and `TENSOR_SHARD` (tile-N-aligned output-channel / sibling sharding via `litenpu_run_parallel_group()` with **zero-copy** direct output writes on `M=1` Decode, `B=1` NCHW Conv, and sibling `gate_up` projections).

2. **1-Homogeneous Per-Token Dynamic `W4A8` Dual-Core LLM Graph**:
   - Keeps low-FLOP control/nonlinearities (`RMSNorm`, `RoPE`, `GQA SDPA`, `KV-Cache`, `SwiGLU`, FP32 residual `Add` — `<0.2%` of FLOPs) in standard ONNX ops on host ORT, while offloading all decoder linear projections (~99.8% of MACs, **0 CPU fallback steps**) to `W4A8 MatMulNBits` islands.
   - Under `--parallel-profile llm_decoder` (auto-selected on multi-core bitstreams via `spec/parallel_policy.json`):
     - `gate_proj` + `up_proj` split cleanly across cores (`OUT_MAP_WHOLE` zero-copy on both Prefill and Decode).
     - `qkv`, `o_proj`, and `down_proj` slice prepacked 4-bit weights `(B, scales, zp)` along `N` at `hw_cfg.tile_n` boundaries with zero re-quantization loss, maintaining **1.0x total VRAM** and **0-ULP bit-exact parity** vs single-core `serial`.

---

## 2. Dependencies & Build the ORT CustomOp Plugin

### Python Dependencies

- **Core (export / rewrite / pure-ORT runner & chat)**: `numpy`, `onnx`, `onnxruntime`, `tokenizers` (HuggingFace Rust tokenizer; zero PyTorch required).
- **Optional (`run_genai_litenpu.py` / `chat_genai_litenpu.py`)**: `onnxruntime-genai` matching your `onnxruntime` version.

```bash
# Production PCIe FPGA build (liblitenpu.so + liblitenpu_ort.so)
make -C driver OUT_DIR=build/demo_pcie_xcku5p_16_2_FULL_200M all ort_plugin

# Host-only mock build (mock://2)
make -C driver OUT_DIR=build/driver_mock LITENPU_ENABLE_MOCK_BACKEND=1 all ort_plugin
```

---

## 3. Export / Rewrite & Dual-Core Compile

### From HuggingFace / ModelScope SafeTensors (`export_llm_litenpu.py`)

```bash
python3 demo/app_common/llm/export_llm_litenpu.py \
  --hf-repo Qwen/Qwen2.5-0.5B-Instruct \
  --hw-dir build/demo_pcie_xcku5p_16_2_FULL_200M \
  --parallel-profile auto \
  --prefill-m 32 --workers 4
```

### From Pre-Exported ONNX LLMs (`rewrite_onnx_llm_litenpu.py`)

```bash
# Dual-core sharded bundle (auto detects litenpu_num_cores=2 from csr.csv -> llm_decoder)
python3 demo/app_common/llm/rewrite_onnx_llm_litenpu.py \
  --onnx-model build/llm_models/onnx-community__Qwen2.5-0.5B-Instruct-ONNX/src/onnx/model_q4f16.onnx \
  --hw-dir build/demo_pcie_xcku5p_16_2_FULL_200M \
  --out-dir build/llm_models/onnx-community__Qwen2.5-0.5B-Instruct-ONNX/bundle_tp2 \
  --parallel-profile llm_decoder --prefill-m 32 --workers 4

# Single-core baseline bundle for A/B comparison (--parallel-profile serial)
python3 demo/app_common/llm/rewrite_onnx_llm_litenpu.py \
  --onnx-model build/llm_models/onnx-community__Qwen2.5-0.5B-Instruct-ONNX/src/onnx/model_q4f16.onnx \
  --hw-dir build/demo_pcie_xcku5p_16_2_FULL_200M \
  --out-dir build/llm_models/onnx-community__Qwen2.5-0.5B-Instruct-ONNX/bundle \
  --parallel-profile serial --prefill-m 32 --workers 4
```

### Optimal LLM Export & Chat Defaults

Both `export_llm_litenpu.py` and `rewrite_onnx_llm_litenpu.py` enable optimal LLM export defaults out of the box (each with an explicit opt-out flag):

- **`--ep-embed-mode 0` (LLM tools only)**: When `--output-format epcontext` is used, LLM bundles default to relative external sidecars (`epctx/` / `pkgs/`) instead of embedding multi-hundred-MB payloads into `model.onnx` (avoids the 2 GiB protobuf limit; generic non-LLM tools keep `--ep-embed-mode 1`). Pass `--ep-embed-mode 1` to embed bytes directly.
- **`--slice-lm-head-last-token` (`slice_lm_head_last_token=True`)**: When retaining a host LM head (`--lm-head-dtype fp16` for SafeTensors export or `--lm-head-dtype keep` for ONNX rewrite), inserts an opset-17 last-token `Slice` (`[B, S, H] -> [B, 1, H]`) before `final_norm` / `lm_head` to eliminate wasted prefill LM-head compute with 0-ULP last-token equivalence (`--no-slice-lm-head-last-token` to disable).
- **`--onchip-io-staging force_m1`**: Stages both `M=1` decode and `M>1` prefill island inputs in the ONCHIP scratchpad whenever the arena fits (`auto` or `off` to override).
- **`--internal-tile-blocked auto`**: Enables internal tile-blocked activation layout automatically (`off` to disable).
- **`--enable-wrapper-fusion` (`enable_wrapper_fusion=True`)**: Emits adapter-local per-island wrapper fusion attributes (`--no-wrapper-fusion` to disable).
- **`ChatConfig.merge_pending_token=True` (`--merge-pending-token`)**: Multi-turn chat folds the prior turn's trailing pending token into the next turn's prefill, saving one standalone `M=1` forward per turn (`--no-merge-pending-token` to restore the legacy standalone forward).
- **Recommended multi-length prefill tiers (`--prefill-m-tiers`)**: `--prefill-m-tiers` stays unset (`None`) by default to preserve fast single-`--prefill-m` exports and unit tests. For production multi-length LLM serving, pass `--prefill-m-tiers 8,16,32` (or `1,8,16,32`) so short/medium/long prompts pick the closest compiled strip tier with `1x` shared weight VRAM.

### Pure-HW LM-Head Offload (`--lm-head-dtype w4`)

Both `rewrite_onnx_llm_litenpu.py --lm-head-dtype w4` (default `keep`) and `export_llm_litenpu.py --lm-head-dtype w4` (default `fp16` for SafeTensors export; `keep`/`w4` for ONNX rewrite) compile the LM head as a dedicated pure-HW W4A8 NPU `lm_head` island with **0 CPU fallback steps**: dense FP16/FP32 weights are quantized with a calibrated per-token unit output scale, while an existing packed `MatMulNBits` LM head is offloaded with its prepacked weights and zero re-quantization loss. The manifest records `lm_head_island` (export) or the `lm_head` island entry (rewrite), and `verify_bundle_hw_parity` includes it alongside the limited decoder-island set (huge-vocab outputs check boundary rows `0` and `seq_len-1` over the full output width).

Large vocabularies are auto-sharded to satisfy v6 plan limits (64-byte templates capped at 64 KiB per step, plus uint16 `out_c`/output headers): `compile_planned_w4_islands_batch` raises each island's shard count to the computed minimum (`max(policy shards, auto-min shards)`). For example, Qwen3.5's `N=248320` at `tile_n=32` needs **8 shards** (the plugin hard cap is `LITENPU_ORT_MAX_SHARDS=8`), while a geometry requiring more shards (e.g. `tile_n=16` needing 16) fails deterministically with a clear error. Sharded LM heads split `N` into tile-N-aligned `OUT_MAP_SLICE_AXIS` output slices with 0-ULP parity.

---

## 4. Independent Single-Turn & Multi-Turn Runners (ORT vs GenAI)

### A. Pure `onnxruntime` Path (`run_ort_llm_litenpu.py` & `chat_ort_litenpu.py`)

Zero dependency on `onnxruntime-genai`; caps ORT CPU threads by default (`--intra-threads`, default `min(4, cpu_count)`) to avoid PCIe IRQ contention during multi-core NPU execution.

```bash
# Single-turn generation + 0-ULP silicon parity check
python3 demo/app_common/llm/run_ort_llm_litenpu.py \
  --bundle-dir build/llm_models/onnx-community__Qwen2.5-0.5B-Instruct-ONNX/bundle_tp2 \
  --plugin build/demo_pcie_xcku5p_16_2_FULL_200M/liblitenpu_ort.so \
  --hw-dir build/demo_pcie_xcku5p_16_2_FULL_200M \
  --uri npu:// --verify-hw-parity --parity-layers 2 \
  --max-new-tokens 64 \
  --prompt "What is an FPGA and why is it useful for AI acceleration?"

# Interactive or scripted multi-turn chat with incremental KV-cache reuse
python3 demo/app_common/llm/chat_ort_litenpu.py \
  --bundle-dir build/llm_models/onnx-community__Qwen2.5-0.5B-Instruct-ONNX/bundle_tp2 \
  --plugin build/demo_pcie_xcku5p_16_2_FULL_200M/liblitenpu_ort.so \
  --uri npu:// \
  --turn "My name is Alice and I work on FPGAs." \
  --turn "What is my name and field?" \
  --turn "/stats"
```

### Qwen3.5 Image Input (Single-Turn ORT Runner)

`rewrite_onnx_llm_litenpu.py` copies vision sidecars (`vision_encoder*.onnx` + external `.onnx_data`, `processor_config.json`, `preprocessor_config.json`, `chat_template.jinja`) into the bundle and records `vision_encoder_model` / `processor_config` / `preprocessor_config` (+ `chat_template`) in `llm_manifest.json` when present. The host ORT CPU vision encoder runs once per runner session; image features are merged into decoder `inputs_embeds` with 3D MRoPE positions on the NPU.

```bash
python3 demo/app_common/llm/run_ort_llm_litenpu.py \
  --bundle-dir <vision_bundle> \
  --plugin build/demo_pcie_xcku5p_16_2_FULL_200M/liblitenpu_ort.so \
  --uri npu:// \
  --image photo.png --prompt "Describe the image briefly." --max-new-tokens 8
```

`--image` is repeatable (attached before user text, chatml/Qwen3.5 templates only; rejected with `--raw-prompt`). Effective resize pixels are capped at `min(--image-max-pixels or 262144, processor longest_edge)` (default 512×512 equivalent, <=256 visual tokens; 1080p inputs are safely downscaled). Preprocessing requires `cv2`; `tokenizer.json` and manifest `llm_config` must provide `image_token_id`, `vision_start_token_id`, and `vision_end_token_id`.

#### Multi-Turn Qwen3.5 Image Chat (`chat_ort_litenpu.py`)

The pure-ORT chat demo supports image input with persistent 3D MRoPE `rope_delta` across turns, cached visual features for O(1) fixed-state/KV `/undo`/`/retry` and rebuilds, and whole-turn context eviction that never splits an image token block:

```bash
python3 demo/app_common/llm/chat_ort_litenpu.py \
  --bundle-dir <vision_bundle> \
  --plugin build/demo_pcie_xcku5p_16_2_FULL_200M/liblitenpu_ort.so \
  --uri npu:// --max-new-tokens 8 \
  --turn "/image photo.png" \
  --turn "Describe the image briefly." \
  --turn "What did I just show you?" \
  --turn "/stats"
```

- `--image PATH` (repeatable) attaches image(s) to the first user turn; `--image-max-pixels N` caps per-image pixels (default processor cap / 262144). In the REPL, `/image PATH [PATH...]` queues image(s) for the next user turn, `/image clear` empties pending images, and `/image` / `/image status` prints capability + pending metadata. `/stats` reports `supports_images`, `image_capability`, pending images, `rope_delta`, `images_in_kv`/`image_tokens_in_kv`, and image turn totals; `/history` shows per-turn image paths/grids/token counts.
- Image input requires a bundle manifest with `vision_encoder_model` (sidecar ONNX + `.onnx_data`), vision token ids in `llm_config`, an `inputs_embeds` decoder with rank-3 `position_ids` + embedding sidecar, a `chatml` template, and the pure-ORT backend. Unsupported bundles/templates/backends (including `chat_genai_litenpu.py`, non-vision Qwen3-0.6B, DeepSeek/Gemma bundles) print a truthful `unsupported` hint and leave pending/KV state unchanged; `--image` on an unsupported model exits with code 2 without running turns.
- Later text-only turns continue using `past_len + rope_delta` positions; later image turns recompute full-sequence 3D MRoPE positions and prefill only the delta embeddings. Context compaction budgets expanded visual tokens and evicts whole turns (or raises a clear error if a single image turn cannot fit).

### B. `onnxruntime-genai` Path (`run_genai_litenpu.py` & `chat_genai_litenpu.py`)

Delegates token search/sampling, streaming detokenization, and C++ KV-cache management to `onnxruntime-genai` (`og.Config` / `og.Model` / `og.Generator`), registering `liblitenpu_ort.so` dynamically in memory via `cfg.overlay(...)` so `genai_config.json` on disk stays 100% portable (zero hardcoded plugin paths).

- **Supported flat text-decoder bundles**: standard KV-cache `qwen2` (including DeepSeek-R1-Distill-Qwen-1.5B), `qwen3`, and `gemma3_text` (Gemma3-1B). `build_genai_config_dict()` builds a portable `genai_config.json` dict matching `model.onnx` IO, normalizes `model.type` to GenAI 0.20 text-decoder types (`gemma3`/`gemma3_text`/`gemma3_vl_text` -> `gemma3_text`, `qwen3_5` -> `qwen3_5_text`, `qwen2` unchanged), sets `filename` to `model.onnx`, and always strips machine-local `custom_ops_library` paths; by default it preserves existing input/output mappings. `ensure_genai_config()` calls it with `repair_existing_io=True` to repair stale `genai_config.json` mappings (dropping graph-invalid standard inputs/outputs and KV/state templates, and filling missing graph-derived ones) while preserving valid upstream/custom fields (e.g. packed KV/search overrides), rewriting the file only when its content changes.
- **Fail-fast unsupported bundles**: bundles with hybrid linear-attention/GDN state (`state_layout=hybrid_gdn` / `layer_types` linear_attention / `past_conv`/`past_recurrent`), vision/multimodal input (`vision_encoder_model` / `vision_config` / `image_token_id`), `inputs_embeds`-only decoders with `embed_tokens_model` sidecars, scalar `num_logits_to_keep` inputs, or unknown `model_type` values are rejected **before** `og.Config`/`og.Model` creation (exit code 2, clean message + copy-pasteable pure-ORT commands). The current Qwen3.5-0.8B text/vision bundles take this path; use `run_ort_llm_litenpu.py` / `chat_ort_litenpu.py` (including `--image` / `/image`) for Qwen3.5. The `custom_ops_library` overlay path is preflighted against GenAI 0.20's allowed directories (model folder or current working directory; run from repository root with the plugin under `build/` or place it in the bundle).
- `/thinking`, `/effort`, and `/image` behavior on the GenAI path uses the shared `chat_common` capability-gated protocol (truthful unsupported hints for Gemma/DeepSeek plain templates and for GenAI image input; no fake state changes). GenAI runners format prompts with the shared manual `format_chat_prompt` (not `og.Tokenizer.apply_chat_template`), so thinking-capable chatml prefixes and effort capability hints stay consistent with the pure-ORT path.

```bash
# Single-turn generation + 0-ULP silicon parity check
python3 demo/app_common/llm/run_genai_litenpu.py \
  --bundle-dir build/llm_models/onnx-community__Qwen2.5-0.5B-Instruct-ONNX/bundle_tp2 \
  --plugin build/demo_pcie_xcku5p_16_2_FULL_200M/liblitenpu_ort.so \
  --hw-dir build/demo_pcie_xcku5p_16_2_FULL_200M \
  --uri npu:// --verify-hw-parity --parity-layers 2 \
  --max-new-tokens 64 \
  --prompt "What is an FPGA and why is it useful for AI acceleration?"

# Interactive or scripted multi-turn chat with persistent C++ og.Generator KV-cache
python3 demo/app_common/llm/chat_genai_litenpu.py \
  --bundle-dir build/llm_models/onnx-community__Qwen2.5-0.5B-Instruct-ONNX/bundle_tp2 \
  --plugin build/demo_pcie_xcku5p_16_2_FULL_200M/liblitenpu_ort.so \
  --uri npu:// \
  --turn "My name is Alice and I work on FPGAs." \
  --turn "What is my name and field?" \
  --turn "/stats"
```

Interactive chat commands (shared REPL protocol for both demos; `/image` is supported by pure-ORT Qwen3.5 vision bundles only and prints a truthful unsupported hint on GenAI/non-vision models):
`/help`, `/stats`, `/history`, `/undo`, `/retry`, `/clear`, `/system <text>`, `/temp <f>`, `/top_p <f>`, `/top_k <i>`, `/rep <f>`, `/max_tokens <i>`, `/thinking on|off|status`, `/effort low|medium|high|off|status`, `/image [PATH...]|clear|status`, `/exit`.

`/thinking` and `/effort` behavior (truthful capability-gated; manual Jinja-free formatter):

- `/thinking on|off|status`: supported only for chatml templates whose `chat_template` declares `enable_thinking`/`<think>`. The default is **thinking off** (`ChatConfig.thinking=False`, `--no-thinking`). Assistant prompt prefixes follow each template's detected branch polarity:
  - **Qwen3.5** (`open_on_true`): `thinking=True` → `<|im_start|>assistant\n<think>\n`; `thinking=False` → `<|im_start|>assistant\n<think>\n\n</think>\n\n`.
  - **Qwen3** (`closed_on_false`): `thinking=True` → `<|im_start|>assistant\n`; `thinking=False` → `<|im_start|>assistant\n<think>\n\n</think>\n\n`.
  - Plain Qwen2.5/other plain chatml templates keep `<|im_start|>assistant\n` unchanged. The Gemma (`<start_of_turn>`/`<end_of_turn>`) template family emits `<bos>` plus `<start_of_turn>{user|model}\n...<end_of_turn>\n` turns (an optional system prompt is prepended to the first user turn content as `{system}\n\n{user}` — no separate `<system>` token is emitted) and encodes with `template_owns_special_tokens=True` so the tokenizer's auto-BOS never duplicates `<bos>`; it has no `enable_thinking`/`reasoning_effort`, so `/thinking` and `/effort` stay truthfully unsupported. Unsupported models print `THINKING_UNSUPPORTED_HINT` and keep state unchanged.
  - Per-turn `thinking` settings and assistant prefixes are recorded on `ChatTurnRecord`, so KV rebuild/eviction reproduces historical turns with their original prefixes while the current setting applies to the next/new turn. When streaming, `<think>...</think>` reasoning and tag text are filtered from stdout; the returned `response`/`reasoning` are split (an open-prefix truncated response with no tags is classified as reasoning, not answer).
- `/effort low|medium|high|off|status`: **currently unsupported** — the manual formatter does not execute Jinja and does not implement native rendering of a template's `reasoning_effort` variable placement/semantics, and it never injects a synthetic `Reasoning effort: ...` system/user directive. `/stats` reports `supports_reasoning_effort=false` and raw scan metadata `template_mentions_reasoning_effort`. Non-off `/effort` (or `--effort`) prints a clear hint explaining either that the template lacks `reasoning_effort` or that it mentions the variable but native template rendering is not implemented; state stays unchanged/off. `ChatConfig.reasoning_effort` normalizes/validates `low|medium|high|off|None` consistently across CLI, REPL, stats, and formatters.

`--thinking`/`--no-thinking` and `--effort` are also accepted by the chat and single-turn runners (capability hints print before generation; `--effort` remains off with a hint when non-off is requested).

---

## 5. Measured Live RK-XCKU5P Dual-Core Performance (`2x 200 MHz`, `FULL`, `npu://`)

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

## 6. Scaling Guide (`135M` to `7B+` on `16 GiB` VRAM)

| Scale | Example Model | Layers / `D` / `FFN` | Est. 1x NPU Weight VRAM | Recommended `--lm-head-dtype` |
|-------|---------------|----------------------|-------------------------|-------------------------------|
| `135M` | `SmolLM2-135M-Instruct` | 30 / 576 / 1536 | `~59 MiB` | `fp16` |
| `0.5B` | `Qwen2.5-0.5B-Instruct` | 24 / 896 / 4864 | `~195 MiB` | `fp16` or `w4` |
| `1.24B` | `Llama-3.2-1B-Instruct` | 16 / 2048 / 8192 | `~530 MiB` | `w4` |
| `7B` | `Qwen2.5-7B` (`16 GiB` target) | 28 / 3584 / 18944 | `~3.8 GiB` | `w4` |

---

## 7. Verification Suites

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

## 8. Future Optimization Reference: Zero-Copy In-Place KV-Cache (`GroupQueryAttention`)

> **Reference Note Only (Not Implemented):** This section records an optional future optimization direction for host-side KV-cache and attention execution; no code changes are implied at present.

- **Zero Hardware / Driver / Compiler Changes**: No modifications are needed in FPGA RTL (`core/`), the C driver (`driver/`), or the v6 compiler (`compiler/`).
- **Pure-Python Graph-Level Switch (`~100–200 LOC`)**: Add an optional flag in `export_llm_litenpu.py` / `rewrite_onnx_llm_litenpu.py` that lowers the decomposed host ONNX Attention subgraph (`Concat` + `Tile` + `MatMul` + `Softmax` + `MatMul`) into ONNX Runtime CPU's native fused `com.microsoft::GroupQueryAttention` operator and enables `"past_present_share_buffer": true` (pre-allocated in-place KV-cache buffer sharing in `genai_config.json` / ORT IO binding).
- **Key Benefit**: Directly reuses upstream ONNX Runtime's mature zero-copy in-place KV-cache management and AVX-512 FlashAttention CPU kernels, while keeping LiteNPU's hardware tile engine, compiler, and C runtime minimal and cleanly decoupled.
- **核心思路备忘**：完全不用动 FPGA RTL、C 驱动或 v6 编译器——只需在 Python 导出/改写器（`export_llm_litenpu.py` / `rewrite_onnx_llm_litenpu.py`）里加一个可选开关，把 Host 侧的散装 Attention 子图生成为 ORT CPU 原生加速的 `com.microsoft::GroupQueryAttention` 并打开 `"past_present_share_buffer": true`。这样用一两百行纯 Python 图改写代码，就能直接复用工业界成熟的零拷贝原地 KV-Cache + AVX-512 FlashAttention 加速，同时保持 LiteNPU 硬件与驱动的纯粹和简洁。
