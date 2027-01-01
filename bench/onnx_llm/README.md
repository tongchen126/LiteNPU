# `bench/onnx_llm` — Generalized LiteNPU LLM Benchmark

Benchmarks any compiled LiteNPU LLM bundle (`llm_manifest.json` + `model.onnx` +
`pkgs/*.pkg.bin`) through the production OpenAI-compatible HTTP/SSE server
(`software/llm/serve_llm.py`). It manages one ephemeral server per bundle
(loading/unloading the model on `npu://` or `baremetal://`) or attaches to an
existing `--endpoint`.

## Suites

| Suite | Method |
|---|---|
| `prefill` | Prompt lengths `64..1600`, `max_tokens=1`; effective prefill tok/s and linear fit vs `prompt_tokens`. |
| `decode` | Completion lengths `64..512` from a short prompt; end-to-end tok/s and linear-fit decode ms/token. |
| `opentpu` | openTPU-style reference: ~512-token prompt prefill and 64 greedy decode tokens after that prompt. |
| `stream_ttft` | SSE streaming: observed TTFT, total time, decode tok/s, chunk rate. |
| `concurrency` | Concurrent requests at `1,2,4` with aggregate tok/s and per-request latency. |

## Usage

```sh
# Managed server on live FPGA (one or more bundles; summary JSON/Markdown under build/llm_benchmark)
python3 bench/onnx_llm/cli.py \
  --bundle-dir build/llm_models/qwen35_0.8b_hf_bundle \
  --hw-dir build/demo_pcie_mig_xcku5p_16_2_FULL_220M \
  --uri npu://0 \
  --out-dir build/llm_benchmark

# Benchmark an already-running server
python3 bench/onnx_llm/cli.py \
  --endpoint http://127.0.0.1:8000/v1 \
  --out-dir build/llm_benchmark

# Fast spot check (no streaming/concurrency)
python3 bench/onnx_llm/cli.py \
  --bundle-dir build/llm_models/qwen35_0.8b_hf_bundle \
  --hw-dir build/demo_pcie_mig_xcku5p_16_2_FULL_220M \
  --uri npu://0 --suites prefill,decode,opentpu
```

Outputs: `build/llm_benchmark/llm_bench_summary.json`,
`build/llm_benchmark/llm_bench_summary.md`, per-model `<model>.json`, and
`build/llm_benchmark/logs/<model>.server.log`.
