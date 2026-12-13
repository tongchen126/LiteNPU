# LiteNPU Targets

`targets/` contains LiteX SoC definitions and a generic AXI IP exporter. A target owns board and SoC choices such as CPU, clocks, DDR, PCIe, UART and interrupts. Reusable compiler, runtime, bundle, and benchmark tools consume its LiteX output artifacts (`csr.csv`, `soc.json`, manifests, firmware, and bitstream) instead of importing target modules.

## Target catalog

| Target | System | Memory/control path | Intended use |
|---|---|---|---|
| `xc7k70t_litenpu_baremetal.py` | HyVision HVS PCIe-OPT01 REV.F, XC7K70T; VexRiscv bare-metal | DDR2 with LiteDRAM NativePort; optional Wishbone mode; UART | Embedded inference and external FPGA peripheral integration. |
| `xc7k70t_litenpu_riscv_linux.py` | Same board; Linux-capable VexRiscv-SMP | DDR2 NativePort, PLIC interrupt, LiteUART | On-FPGA Linux applications, kernel/platform driver, UIO and framework runtime. |
| `xc7k70t_litenpu_pcie.py` | Same board; PCIe Gen2 endpoint and boot ROM | Host PCIe MMIO/DMA/MSI plus device DDR2 | Linux host-controlled accelerator card. |
| `zynq_litenpu_axi.py` | Generic Zynq-7000 / Zynq UltraScale+ AXI IP exporter | AXI-Lite CSRs and AXI4 DMA master | Export `zynq_litenpu_axi.v` for Vivado block design or RTL integration. |

The three XC7K70T targets use the board platform supplied by the parent LiteX workspace. The generic Zynq target exports a board-independent module; clock/reset, AXI interconnect, PS DDR or PL memory, interrupts and device tree must be connected for the actual board. The repository has a Zynq-oriented Linux build helper, but a turnkey block design/device-tree package is board-specific.

## Build examples

Elaborate and build the bare-metal XC7K70T target:

```sh
source env.sh
python3 targets/xc7k70t_litenpu_baremetal.py \
  --ddram-width 32 \
  --features CNN \
  --tile-m 16 --tile-n 16 --tile-k 16 \
  --simd-k 8 --lanes-n 8 \
  --build --output-dir build/target_baremetal
```

Build the RISC-V Linux SoC with a larger feature set:

```sh
python3 targets/xc7k70t_litenpu_riscv_linux.py \
  --features VIT --onchip-arena-kb 64 \
  --num-cores 1 \
  --build --output-dir build/target_riscv_linux
```

Export the Zynq AXI accelerator RTL and metadata without running board synthesis:

```sh
python3 targets/zynq_litenpu_axi.py \
  --features FULL \
  --dma-bus-width 128 \
  --mem-is-device-local 0 \
  --build --output-dir build/target_zynq_ip
```

Build the PCIe reference SoC (requires its platform dependencies and the appropriate FPGA toolchain):

```sh
python3 targets/xc7k70t_litenpu_pcie.py \
  --features CNN --nlanes 4 --ddram-width 32 \
  --build --output-dir build/target_pcie
```

Use `--no-compile`/`--no-compile-gateware` where available for faster elaboration/software iteration; inspect each target's `--help` because generic LiteX and target-specific arguments differ.

## Common configuration options

| Option | Effect |
|---|---|
| `--features EXPR` | Select `CORE_BASE`, `POINTWISE`, `SPATIAL2D`, `TRANSFORMER`, `LOWBIT`, or presets (`CNN`, `SEQ_TF`, `VIT`, `FULL`). |
| `--tile-m/n/k` | Set output and reduction tile geometry. |
| `--simd-k`, `--lanes-n` | Set inner dot-product width and parallel output lanes. |
| `--num-cores` | Instantiate multiple independent engines where supported (target implementations allow 1–8). Area and memory bandwidth scale with core count. |
| `--onchip-arena-kb` | Allocate per-engine activation scratchpad BRAM. |
| `--npu-clk-freq` | Request an engine clock separate from `sys`; the target must generate a valid clock and use a supported CDC path. |
| `--litenpu-mode` | Choose `auto`, `native`, or `wishbone` for the XC7K70T targets. AXI exporter configures an AXI master directly. |
| `--ddram-width` | Select the XC7K70T DDR2 width/capacity where exposed by the target. |
| `--dma-bus-width`, `--phys-addr-width` | Configure AXI DMA width and physical byte-address width in the Zynq exporter. |

The valid geometry depends on DMA width, tile alignment, and optional features. Use a matching target `csr.csv` as compiler input rather than assuming build defaults.

## Target output is the interface

LiteX output directories typically include `csr.csv`, `soc.json`, `gateware/`, and BIOS/software artifacts. `add_litenpu()` adds LiteNPU constants including tile geometry, SIMD width, DMA bus width, feature mask, dtype mask, engine count, arena size, and memory address information. Keep those files with the bitstream and model package.

The later stages can then use the directory without importing the target:

```sh
python3 compiler/cli.py --model model_int8_qdq.onnx \
  --hw-dir build/target_baremetal --output build/model.pkg.bin

python3 deploy/build_hw.py --soc-dir build/target_baremetal \
  --output-dir build/hw_bundle
```

`--features` also appears as a mask in hardware readback. Package loading verifies that its required bits are present in the programmed target. A different board, clock, DMA width, or memory map can therefore produce a different hardware config and a differently lowered package while using the same compiler/runtime interface.

## Porting to another LiteX board

1. Start with that board's LiteX platform and SoC target; initialize clock/reset, CPU (if used), CSR bus, and memory.
2. Call `add_litenpu(self, mode="auto", ...)` after the relevant SoC buses/memory are ready. For SDRAM, NativePort is generally preferred for tensor traffic; provide a real memory interface for AXI systems.
3. Decide how host software will access CSRs, DMA memory, interrupts and cache maintenance. Export the needed device-tree or userspace metadata for Linux.
4. Build to a clean output directory and preserve `csr.csv`/`soc.json`/manifest artifacts.
5. Compile a supported quantized model against that output directory, verify with the emulator/C runtime, then test the exact board path.

Do not copy board assumptions from the XC7K70T targets blindly: physical address offsets, cache policy, DMA address width, clocks, reset sequencing, and interrupt semantics are board/SoC-specific.

For SoC API details see [`../soc/README.md`](../soc/README.md); for deployment guides see [`../demo/README.md`](../demo/README.md).
