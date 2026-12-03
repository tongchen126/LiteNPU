# `litexnn.bench` — Hardware Verification & Performance Bottleneck Analysis

This directory contains the on-board verification and performance bottleneck analysis tools for **LiteXNN**:

| File | Role |
|------|------|
| `run_hw_test.py` | Standard end-to-end hardware verification & MNIST MLP/CNN bit-exactness runner (Unit U7). |
| `workloads.py` | Parametric synthetic `.pkg.bin` microbenchmark builder (GEMM K-sweep, MNK scaling, M-row padding, `max_k_chunk` splitting, Conv2D `1x1` vs `3x3` `im2col`/compaction, standalone CPU fallback ops) and 6-architecture INT8 QDQ ONNX suite generator. |
| `profiler.py` | `[SCHED]` `DEBUG_INFO` / `DEBUG_PROFILE` serial telemetry parser, linear K-tile regression fitter, and exact zero-stall RTL FSM cycle model (`TileEngine`). |
| `analyze_bottlenecks.py` | End-to-end automated bottleneck analyzer running 4 hardware experiment suites over JTAG + UART (`/dev/ttyUSB0`) and exporting JSON + Markdown reports. |

## Quickstart

Run all 4 hardware bottleneck experiments on a connected XC7K70T board (with `--load` to program volatile SRAM via JTAG):

```sh
PATH="/root/conda_envs/litexR1/bin:$PATH" \
  /root/conda_envs/litexR1/bin/python3 bench/analyze_bottlenecks.py \
  --soc-dir /tmp/opencode/litexnn/soc_xc7k70t \
  --work-dir /tmp/opencode/litexnn/perf_analysis \
  --port /dev/ttyUSB0 \
  --baud 115200 \
  --cable digilent_hs2 \
  --load
```

Outputs are written under `--work-dir`:
- `bottleneck_report.json` — Full structured per-job, per-layer, K-sweep regression, scheduler, and `LXSL` transport telemetry.
- `bottleneck_report.md` — Summary Markdown tables across all 4 experiment suites.
