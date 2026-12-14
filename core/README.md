# LiteNPU Core

`litenpu.core` contains the reusable Migen/LiteX compute datapath. The top-level `TileEngine` is independent of a particular external memory bus: it accepts command/data stream endpoints, while `LiteNPUCore` in `soc/integration.py` connects those streams to LiteDRAM NativePort, Wishbone, or AXI DMA.

## Datapath overview

```text
TensorDMA → activation/weight ping-pong buffers → SIMD PE array
                                               ↓
                                  output-stationary INT32 accumulator
                                               ↓
                 zero-point compensation → requantize / LUT / clamp
                                               ↓
                                  output packer → TensorDMA

CommandRing/CSRs → tile FSM ── shared DMA stream mux ── optional engines
```

The base matrix core tiles GEMM and convolution work, retains partial sums in the accumulator, and applies fixed-point output scaling in the epilogue. Optional engines are synthesized only when their `HWFeature` bit is present in `HardwareConfig.features`.

## Feature blocks

| Feature | Bit | Blocks in this directory | Principal operation classes |
|---|---:|---|---|
| `CORE_BASE` | `0x00` | `SIMDPEArray`, `TileAccumulator`, `RequantEpilogue`, ping-pong buffers, `CommandRing`, tile FSM | INT8 GEMM/linear with symmetric weights, accumulator and requantization |
| `POINTWISE` | `0x01` | `PointwiseEngine`, `LutTableBuffer`, `DMA2DOpEngine`, shared stream mux | UINT8/asymmetric quantization, elementwise Add/Mul, LUT activation, 2D copy/fill/resize/gather |
| `SPATIAL2D` | `0x02` | `Spatial2DUnit` and line/window buffers | Sliding-window and dilated Conv2D, depthwise Conv2D, Max/Avg/GlobalAvgPool |
| `TRANSFORMER` | `0x04` | `TileTransposeUnit`, `NormReduceEngine` | Dynamic activation BMM, transpose, LayerNorm, RMSNorm, row Softmax |
| `LOWBIT` | `0x08` | `WeightUnpacker` | Packed INT4/UINT4 W4A8, per-channel/group scaling |

Feature bits are composable. Presets are `CNN=POINTWISE|SPATIAL2D`, `SEQ_TF=POINTWISE|TRANSFORMER`, `VIT=POINTWISE|SPATIAL2D|TRANSFORMER`, and `FULL` (all optional blocks). The feature mask is exported through CSRs and package requirements. Consult `common.py` for the canonical bit definitions and `compiler/lowering_passes.py` for the compiler's hardware predicates.

## Important modules

| File | Responsibility |
|---|---|
| `engine.py` | `TileEngine`: top-level operation FSM, capability gating, stream wiring, command ring integration, and engine CSRs. |
| `pe.py` | SIMD INT8 processing array. |
| `accum.py` | Output-stationary INT32 accumulation over the configured tile. |
| `epilogue.py` | Fixed-point requantization, offset, clamp, and activation output path. |
| `buffers.py` | Activation/weight double buffering, epilogue/LUT parameter storage, and output packing. |
| `zp_comp.py` | Zero-point correction sums for asymmetric quantization. |
| `unpack.py` | Online packed low-bit weight decode and group-quant handling. |
| `pointwise.py` | Elementwise operations and programmable activation lookup. |
| `spatial2d.py` | Window generation and spatial convolution/pooling. |
| `transpose.py` | Tiled matrix transpose and dynamic activation BMM. |
| `norm_reduce.py` | Row normalization and softmax operations. |
| `dma_ops.py`, `subengine.py` | Streaming copy/fill/resize/gather operators and shared DMA mux/command helpers. |
| `cmd_ring.py` | Hardware descriptor queue and automatic tile dispatch interface. |
| `csr_defs.py` | CSR layouts, readback capability fields, and command queue/interrupt logic. |

## Configure and instantiate

Most LiteX applications should use `litenpu.soc.add_litenpu()`, which chooses the memory adapter and publishes hardware metadata. Instantiate `TileEngine` directly when building a custom bus adapter or a focused RTL simulation:

```python
from litenpu.common import HWFeature, HardwareConfig
from litenpu.core import TileEngine

cfg = HardwareConfig(
    tile_m=16, tile_n=16, tile_k=16,
    simd_k=8, lanes_n=8,
    dma_bus_width=128,
    features=HWFeature.CNN,
)
engine = TileEngine(cfg=cfg, cmdq_depth=32)
# Connect engine.rd_cmd / rd_data / wr_cmd / wr_data / wr_done to a DMA adapter.
```

The geometry must satisfy the validation rules in `HardwareConfig`: positive dimensions, `tile_k` divisible by `simd_k`, `tile_n` divisible by `lanes_n`, a DMA width supported by the config, and alignment between tile sizes and the DMA word width. `LOWBIT` additionally requires an even K tile. Prefer using the hardware config exported by the target when compiling a model.

## Resource and throughput interpretation

For the reference `SIMD_K=8`, `LANES_N=8` design, the W8A8 datapath performs 64 MAC/cycle (12.8 GOPS array peak at 100 MHz, counting a MAC as two operations). W4A8 with `LOWBIT` can perform 128 MAC/cycle (25.6 GOPS peak at 100 MHz). These figures exclude dispatch, memory stalls, padding and CPU fallback.

One **XC7K70T reference-target example** full-SoC comparison (including CPU, DDR controller/PHY, and other system logic) reported these Slice LUT and DSP48E1 totals. It is included as a concrete area example; the `TileEngine` itself is platform-independent:

| Configuration | Slice LUTs (% of 41k device) | DSP48E1 (% of 240 device) | Increment from `CORE_BASE` |
|---|---:|---:|---:|
| `CORE_BASE` | 13,325 (32.5%) | 116 (48.3%) | — |
| `CNN` | 22,901 (55.9%) | 157 (65.4%) | +9,576 LUT / +41 DSP |
| `SEQ_TF` | 25,577 (62.4%) | 171 (71.3%) | +12,252 LUT / +55 DSP |
| `VIT` | 29,250 (71.3%) | 189 (78.8%) | +15,925 LUT / +73 DSP |
| `CNN+LOWBIT` | 29,498 (72.0%) | 195 (81.3%) | +16,173 LUT / +79 DSP |
| `FULL` | 35,054 (85.5%) | 227 (94.6%) | +21,729 LUT / +111 DSP |

These are synthesis-report figures for one 100 MHz XC7K70T reference build configuration. They show the cost of adding feature coverage to that complete example system but do not isolate the core alone. The feature deltas are approximate for this configuration; synthesized logic is not guaranteed to be additive across another target, tile geometry, FPGA family, or tool version.

For a workload, report tile-only and end-to-end throughput separately. `bench/analyze_bottlenecks.py` and `bench/run_hw_test.py` report cycles, stalls, logical/padded operation rates, and relevant execution breakdowns.

## Extending the core

1. Define the operation/configuration ABI in `common.py` and the corresponding compiler mapping if a new model operator is introduced.
2. Implement an engine or datapath block in Migen, using the existing stream handshake and 2D DMA command helpers.
3. Gate it through `HWFeature` when it is an optional area/coverage choice, and publish the capability in the existing CSR readback path.
4. Connect it in `TileEngine` and implement matching runtime dispatch and emulator behavior.
5. Verify the block in Migen simulation, C/emulator parity and (when available) Vivado `xsim`/hardware; include synthesis and timing data for area-affecting changes.

See the [SoC integration guide](../soc/README.md) for bus integration and the [project README](../README.md) for the feature matrix, tile-utilization formula, and benchmark examples.
