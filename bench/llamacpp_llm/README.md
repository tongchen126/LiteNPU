# `bench/llamacpp_llm` — General-Purpose LiteNPU `llama.cpp` Benchmark Suite

Pure-stdlib benchmark package mirroring [`bench/onnx_llm/`](../onnx_llm/README.md)
and aligned with [`software/llamacpp/`](../../software/llamacpp/README.md).
Depends exclusively on the Python standard library and
`software/llamacpp/launcher.py` (zero imports from `software/llm/`,
`onnxruntime`, `numpy`, `fastapi`, or `uvicorn`).

## Suites

| Suite | Method |
|---|---|
| `llama_bench` | Native `llama-bench -nkvo 1 -o json` across one or more `.gguf` models (`--model` / `--models-dir`) with Dense/MoE auto-detection, `--moe-mode auto\|cache\|cpu-moe\|none\|ablation`, optional `--include-cpu-baseline` (`-ngl 0`), live NPU monitor telemetry (peak/after VRAM, H2C/C2H MB, completed/failed jobs, per-core busy/stall cycles), and `LITENPU_MOE_STATS=1` parsing. |
| `reference` | Spawns managed `software/llamacpp/serve.py` (or attaches to `--endpoint`) and measures the `512p+64` HTTP/SSE reference point: fresh ~512-token prefill (`max_tokens=1`) followed by SSE streaming (`max_tokens=64`) reporting prefill tok/s, TTFT, stream decode tok/s, and NPU counters. |
| `concurrency` | Runs multi-user concurrent decode (`M > 1`) on managed `serve.py -np <max_C>` (or `--endpoint`) across `--concurrency` (default `1,2,4,8`; supports `1,2,4,8,16`) with unique ~40-token prompts (`--no-cache-prompt`, `temperature=0`), reporting wall time, aggregate tok/s, per-request tok/s, latency min/mean/max, NPU duty cycle, stall ratio, H2C/C2H MB, and `failed_jobs`. |
| `all` | Runs `llama_bench,reference,concurrency`. |

## Usage

Both direct script and module invocation work without `PYTHONPATH`:

```sh
# Dry-run plan preview (inspects GGUF Dense vs MoE metadata without touching FPGA hardware)
python3 bench/llamacpp_llm/cli.py \
  --model build/models/qwen3-0.6b-q4_k_m.gguf \
  --uri npu://0 \
  --dry-run

# Module invocation with MoE ablation + CPU baseline on a directory of GGUF models
python3 -m litenpu.bench.llamacpp_llm.cli \
  --models-dir build/models \
  --uri npu://0 \
  --suites llama_bench \
  --moe-mode ablation \
  --include-cpu-baseline \
  --out-dir build/llamacpp_benchmark

# Full benchmark (llama_bench + 512p+64 reference + concurrency 1,2,4,8)
python3 bench/llamacpp_llm/cli.py \
  --model build/models/qwen3-30b-a3b-q4_k_m.gguf \
  --uri npu://0,npu://1 \
  --suites all \
  --concurrency 1,2,4,8 \
  --out-dir build/llamacpp_benchmark

# Attach reference + concurrency suites to an already-running OpenAI server
python3 bench/llamacpp_llm/cli.py \
  --endpoint http://127.0.0.1:8000/v1 \
  --suites reference,concurrency \
  --concurrency 1,2,4,8 \
  --out-dir build/llamacpp_benchmark
```

## Outputs

Default output directory: `${LITENPU_BUILD_DIR:-build}/llamacpp_benchmark`

- `llamacpp_bench_summary.json` — full structured results, dynamically queried device info, per-core cycle deltas, and MoE stats
- `llamacpp_bench_summary.md` — GitHub-Flavored Markdown summary tables
- `logs/<model>.llama_bench.<regime>.log` and `logs/<model>.serve.log` — raw per-run logs
