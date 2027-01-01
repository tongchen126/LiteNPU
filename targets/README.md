# LiteNPU Targets

`targets/` contains **reference LiteX SoC definitions and an AXI IP export example**. A target owns system choices such as CPU, clocks, memory, host links, UART, and interrupts. Reusable compiler, runtime, bundle, and benchmark tools consume its LiteX output artifacts (`csr.csv`, `soc.json`, manifests, firmware, and bitstream) instead of importing target modules. The targets listed here are examples for the named hardware platforms; they are not generic board-independent targets. For another board, use its LiteX platform and create/adapt a target following the porting notes below.

## Target catalog

| Reference target example | Example system | Example memory/control path | Intended use |
|---|---|---|---|
| `xc7k70t_litenpu_baremetal.py` | HyVision HVS PCIe-OPT01 REV.F, XC7K70T; VexRiscv bare-metal | DDR2 with LiteDRAM NativePort; optional Wishbone mode; UART | Embedded inference and external FPGA peripheral integration. |
| `xc7k70t_litenpu_riscv_linux.py` | Same board; Linux-capable VexRiscv-SMP | DDR2 NativePort, PLIC interrupt, LiteUART | On-FPGA Linux applications, kernel/platform driver, UIO and framework runtime. |
| `xc7k70t_litenpu_pcie.py` | Same board; PCIe Gen2 endpoint and boot ROM | Host PCIe MMIO/DMA/MSI plus device DDR2 | Linux host-controlled accelerator card. |
| `rk_xcku5p_litenpu_baremetal.py` | AliExpress RK-XCKU5P; VexRiscv (Wishbone CPU) | DDR4 256-bit native DMA ports, serial UART, optional SD | Embedded inference and scheduler firmware. |
| `rk_xcku5p_litenpu_riscv_linux.py` | RK-XCKU5P; Linux-capable VexRiscvSMP (native 128-bit CPU ports up-converted to 256-bit DDR4) | DDR4 256-bit native DMA ports, PLIC, LiteUART | Linux on the FPGA with `soc.json` for device-tree generation. |
| `rk_xcku5p_litenpu_pcie.py` | RK-XCKU5P; Gen3 x4 endpoint and self-test ROM (cacheless VexRiscv Wishbone boot core) | Host MMIO/DMA/MSI and 2 GiB device DDR4 (256-bit native DMA ports) | Linux host-controlled accelerator card. |
| `rk_xcku5p_litenpu_mig_pcie.py` | RK-XCKU5P; Gen3/Gen2 x4 endpoint with Vivado MIG DDR4-2666 IP and self-test ROM (cacheless VexRiscv Wishbone boot core) | Host MMIO/DMA/MSI and 2 GiB device DDR4 on a 256-bit AXI4 `ui_clk` fabric with `mem_status` readiness CSR | Linux host-controlled accelerator card without LiteDRAM `USPDDRPHY`. |
| `zynq_litenpu_axi.py` | Generic Zynq-7000 / Zynq UltraScale+ AXI IP exporter | AXI-Lite CSRs and AXI4 DMA master | Export `zynq_litenpu_axi.v` for Vivado block design or RTL integration. |

Reference targets import platforms from `litex-boards` where available. If a target needs a platform that is not upstream, the target itself documents the dependency; do not assume a parent workspace layout. The AXI IP exporter is generic at the RTL interface, but its included SoC wrapper demonstrates a Zynq-style integration. Clock/reset, AXI interconnect, processor-visible memory, interrupts, and device tree must be connected for the actual system. The repository has a processor/FPGA Linux build helper, but a turnkey block design/device-tree package for a particular board is not provided.

## Build examples

### RK-XCKU5P

Use a `litex-boards` installation that includes `aliexpress_rk_xcku5p`, matching LiteX, LiteDRAM and LitePCIe, and the RISC-V cross compiler. These commands generate RTL, constraints and firmware. Remove `--no-compile-gateware` to run Vivado and produce a bitstream.

```sh
source env.sh
python3 targets/rk_xcku5p_litenpu_baremetal.py --build --no-compile-gateware --output-dir build/rk_baremetal
python3 targets/rk_xcku5p_litenpu_riscv_linux.py --build --no-compile-gateware --output-dir build/rk_linux
python3 targets/rk_xcku5p_litenpu_pcie.py --build --no-compile-gateware --driver --output-dir build/rk_pcie
python3 targets/rk_xcku5p_litenpu_mig_pcie.py --build --no-compile-gateware --driver --output-dir build/rk_pcie_mig
```

For LLM/MoE acceleration (RTL Top 1/2: `GEMM` `DType.INT32` direct-out + `CORE_BASE+LOWBIT` feature subset + large URAM288 on-chip scratchpad, omitting `POINTWISE`/`SPATIAL2D`/`TRANSFORMER` units to free CLB area while mapping `onchip_scratchpad_mem` onto UltraScale+ `URAM288` via the default `--scratchpad-ram-style ultra`), build with `deploy/build_hw.py` into `$LITENPU_BUILD_DIR`:

```sh
source env.sh && litenpu_source_vivado
python3 deploy/build_hw.py \
  --target targets/rk_xcku5p_litenpu_mig_pcie.py \
  --output-dir "${LITENPU_BUILD_DIR}/rk_xcku5p_llm_top12" \
  --features CORE_BASE+LOWBIT \
  --onchip-arena-kb 512 \
  --npu-clk-freq 220e6 \
  -- --num-cores 2 --simd-k 16 --lanes-n 16
```

With 2 cores and 256-bit DMA, `--onchip-arena-kb 512` uses `32/64` `URAM288` (`1024 KiB` total on-chip scratchpad) and `--onchip-arena-kb 1024` uses `64/64` `URAM288` (`2048 KiB` total). Both export `LITENPU_FEATURE_MASK = 0x08` (`CORE_BASE | LOWBIT`) and `LITENPU_DTYPE_MASK = 0x72` (`INT8`, `INT32`, `INT4`, `UINT4`) in `csr.csv` and `hw_manifest.json`. If 220 MHz does not close timing on a given Vivado seed/configuration, retry with `--npu-clk-freq 200e6`.

The board runs `sys` at 100 MHz by default. The fixed 32-bit DDR4 interface gives each engine 256-bit native ports. Use multiples of 32 for `--tile-n` and `--tile-k` (default M/N/K: 32/32/32; SIMD_K/LANES_N: 16/16; 128 KiB on-chip arena). Phase 1 CDC XDC constraints are enabled by default when an asynchronous NPU clock is used; pass `--no-cdc-xdc` to disable them. Compile packages against the corresponding `csr.csv`.

The three LiteDRAM targets share `_add_ddr4()` in `rk_xcku5p_litenpu_baremetal.py`: 32-bit DDR4 (`MT40A512M16`, 2 GiB, `l2_size=0`) with the tuned LiteDRAM `ControllerSettings(cmd_buffer_depth=16, cmd_buffer_buffered=False, read_time=128, write_time=64, refresh_postponing=4, with_auto_precharge=True)` matching XC7K70T, plus dedicated 256-bit native LiteDRAM ports for LiteNPU DMA. CPU main memory stays on the 32-bit Wishbone bus for the bare-metal (`vexriscv`/`standard`) and PCIe (cacheless `vexriscv`/`minimal` boot core) targets, matching their XC7K70T counterparts; only the Linux VexRiscvSMP target uses native CPU memory ports.

The optional `rk_xcku5p_litenpu_mig_pcie.py` target replaces LiteDRAM `USPDDRPHY` with the Vivado MIG DDR4-2666 IP (`rk_xcku5p_ddr4`, 2x MT40A512M16LY-075, 2 GiB, `AxiNarrowBurst=true`, `System_Clock=No_Buffer` on the same shared 200 MHz `clk200`). The MIG UI clock (333.25 MHz) hosts a flat 256-bit AXI4 / 48-bit byte-address fabric; CPU main memory (`CPUAXIMemoryBridge`, 32->256-bit), PCIe host DMA (`VRAMDMAAXIBridge`, 128->256-bit), and every LiteNPU AXI core (256-bit) cross into the UI domain via explicit `AXIClockDomainCrossing` async FIFOs and registered AXI slices before a non-interleave `AXIInterconnectShared`. A checked 48->31-bit MIG AXI adapter rejects out-of-range addresses instead of truncating them. No LiteDRAM `add_sdram`/`USPDDRPHY` is instantiated; CPU `main_ram` (`0x40000000`, 1 GiB) is readiness-gated until MIG calibration completes. The target exposes a `mem_status` CSR bank (`mem_status_ready`, slot 23 / BAR0 offset `0xB800`) that the shared boot ROM polls before memory access. It keeps the same 1 MiB BAR0 CSR map (`0x2000`, `0x5800`, ...), device IDs, boot ROM, MSI, XADC/DNA/SPI-flash/buttons behavior, and `--with-standard-bios` fallback; `--build --no-compile-gateware` checks RTL/Tcl/XDC without Vivado, while a bitstream requires a Vivado build. Use relative `--output-dir build/...` paths as in the examples above.

* **Bare-metal and Linux** map 1 GiB at `0x40000000`. Both support `--with-sdcard` or `--with-spi-sdcard`. Linux uses the prebuilt single-core native-memory VexRiscvSMP variant (`..._Ldw128_Ood`, `l2_size=0`) with its 128-bit I$/D$ native LiteDRAM ports adapted to the 256-bit DDR4 controller by target-local LiteDRAM-native up-converters (zero `sbt`); `--with-wishbone-memory` selects the prebuilt Wishbone-memory fallback (`..._Ood_Wm`). LiteNPU accesses DDR4 directly. Its completion IRQ is enabled by default.
* **PCIe** uses the onboard oscillator for startup, a 125 MHz engine clock (`--npu-clk-freq 0` for synchronous operation), and a 1 MiB BAR0. `--pcie-speed gen3` (default, `10ee:9034`) or `gen2` (`10ee:9024`) selects the x4 link speed; both IDs are matched by `driver/kernel`. The BAR0 CSR map is identical to the XC7K70T PCIe target, so the same kernel driver and userspace backend apply. The host DMA path stays 128-bit (16-byte aligned) and `VRAMDMABridge` reaches the full 2 GiB of device DDR4 through a 128-to-256-bit LiteDRAM port converter. `--driver` additionally generates LitePCIe software. The boot ROM calibrates DDR4 and runs the CommandRing self-test before handoff. `--with-standard-bios` selects the interactive BIOS instead.
* **Board options** (the three LiteDRAM targets and the MIG target): `--with-buttons` (user buttons as GPIO), `--with-spi-flash` (memory-mapped MX25U51245G), `--with-dna`. The fan is always driven on. Ethernet/Etherbone, QSFP and MIPI are not wired up.
* **Telemetry:** UltraScale+ SYSMONE4 is exposed as the `xadc` CSR bank (10-bit codes). `deploy/transport.py` reads the `xadc_hwmon_*` constants of `csr.csv` and the boot ROM reads the `LITENPU_XADC_*` constants of `soc.h`; both come from the LiteX `USPSystemMonitor` (7-Series: `S7SystemMonitor`) via `add_litenpu_sysmon_constants()`, so temperature and voltage conversion is correct for both families.
* **Programming:** the board's JTAG is an FT2232; the target exports `LITENPU_JTAG_CABLE = "ft2232"` (`csr.csv` `litenpu_jtag_cable`, copied to `hw_manifest.json` `jtag_cable` by `deploy/build_hw.py`), so the tools pick the cable from the build directory. Pass `--cable` only to override it.

### XC7K70T and Zynq

Reference board targets depend on the platform modules their target files import (see each module header); they are not generic board-independent targets. Install a matching `litex-boards` revision when the platform is available upstream. The Zynq exporter below is self-contained and only emits RTL.

**Example only:** elaborate and build the bare-metal XC7K70T reference target once its platform module is importable:

```sh
source env.sh
python3 targets/xc7k70t_litenpu_baremetal.py \
  --ddram-width 32 \
  --features CNN \
  --tile-m 16 --tile-n 16 --tile-k 16 \
  --simd-k 8 --lanes-n 8 \
  --build --output-dir build/target_baremetal
```

**Example only:** build the RISC-V Linux reference SoC with a larger feature set:

```sh
python3 targets/xc7k70t_litenpu_riscv_linux.py \
  --features VIT --onchip-arena-kb 64 \
  --num-cores 1 \
  --build --output-dir build/target_riscv_linux
```

**Example only:** export the Zynq-style AXI accelerator RTL and metadata without running board synthesis:

```sh
python3 targets/zynq_litenpu_axi.py \
  --features FULL \
  --dma-bus-width 128 \
  --mem-is-device-local 0 \
  --build --output-dir build/target_zynq_ip
```

**Example only:** build the PCIe reference SoC (requires the platform its target imports and the appropriate FPGA toolchain):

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
| `--litenpu-mode` | Choose `auto`, `native`, or `wishbone` on targets that expose these modes. The AXI example connects an AXI master. |
| `--ddram-width` | Example-target option for selecting that platform's DDR width/capacity. |
| `--dma-bus-width`, `--phys-addr-width` | Configure AXI DMA width and physical byte-address width in the AXI IP exporter example. |

The valid geometry depends on DMA width, tile alignment, and optional features. Use a matching target `csr.csv` as compiler input rather than assuming build defaults.

## Target output is the interface

LiteX output directories typically include `csr.csv`, a CSR JSON (`csr.json` by default, or `soc.json` when the target/wrapper passes `--csr-json`), `gateware/`, and BIOS/software artifacts. `add_litenpu()` adds LiteNPU constants including tile geometry, SIMD width, DMA bus width, feature mask, dtype mask, engine count, arena size, and memory address information. Keep those files with the bitstream and model package.

The later stages can then use the directory without importing the target:

```sh
python3 compiler/cli.py --model model_int8_qdq.onnx \
  --hw-dir build/target_baremetal --output build/model.pkg.bin

python3 deploy/build_hw.py --soc-dir build/target_baremetal \
  --output-dir build/hw_bundle
```

`--features` also appears as a mask in hardware readback. Package loading verifies that its required bits are present in the programmed target. A different board, clock, DMA width, or memory map can therefore produce a different hardware config and a differently lowered package while using the same compiler/runtime interface.

## Adding a new board

Everything the tools, firmware and kernel driver need to know about a board travels through the target's LiteX output directory; none of it is re-typed in `compiler/`, `deploy/`, `bench/`, `software/` or `driver/`. A new `targets/<board>_litenpu_*.py` honours this contract (enforced for **every** `targets/*.py` by `test/test_targets_contract.py`, which elaborates each available target with `--no-compile`, skipping targets whose platform is not installed, and checks the generated files):

| Contract item | What the target does | Checked in the build output |
|---|---|---|
| System Monitor | After `soc.xadc = S7SystemMonitor()` / `USPSystemMonitor()`, call `add_litenpu_sysmon_constants(soc)` (`litenpu.soc`). It copies the LiteX `xadc_hwmon_*` values into `LITENPU_XADC_{TEMP_SCALE,TEMP_OFFSET,ADC_DIVISOR,VOLTAGE_SCALE,VOLTAGE_DIVISOR}`. Never hand-copy conversion factors. | All five constants in `soc.h`, equal to `csr.csv` `xadc_hwmon_*`, whenever an `xadc` bank exists. |
| JTAG cable | `add_litenpu_jtag_cable(soc, "<openFPGALoader cable>")` (`LITENPU_JTAG_CABLE`): the cable is a property of the board target, not of the downstream tools. Targets that are never loaded over JTAG (the Zynq AXI IP exporter) are listed explicitly in `_JTAG_CABLE_EXEMPT` of the contract test. | `csr.csv` `litenpu_jtag_cable` and `soc.h`; `deploy/build_hw.py` writes `jtag_cable` to `hw_manifest.json`. |
| PCIe BAR0 CSR map | PCIe targets use `csr_map = litenpu_pcie_csr_map(board_gpio="<bank>")` (`litenpu.soc`), the one map pinned by `driver/kernel/bus/npu_pci.c`: core0 `0x2000`, `pcie_dma0` `0x2800`, `pcie_msi` `0x3000`, `pcie_phy` `0x3800`, `vram_dma` `0x5800`, `litenpu1..7` from `0x8000` in `0x800` steps. Only slot 14 (`0x7000`, `switches`/`buttons`) is board specific. | Bank and register offsets in `csr.csv` equal the shared map and the `NPU_PCI_*` defines in `npu_pci.c`. |
| PCIe device ID | Chosen by the PHY (`S7PCIEPHY`: `0x7020 + lanes`; `USPPCIEPHY`: `0x9020/0x9030/0x9040 + lanes`). Enumeration precedes any CSR access, so the ID must be listed in `npu_pci_ids[]` of the kernel driver. | The `CONFIG.Device_ID` / `CONFIG.PF0_DEVICE_ID` of the generated IP tcl is in `npu_pci_ids[]`. |
| Parser style | `LiteXArgumentParser`, `choices=` before `help=`, aligned `help=` columns. | `check_target_parser_style.py` / `check_target_parser_alignment.py` from `litex-boards`. |
| Decoupling | Downstream code never imports a target (`test_soc_u7` guards `import`, `from ... import`, `importlib.import_module` and `spec_from_file_location`); targets may import each other. | Static AST scan of all non-target Python files. |

Run the contract test after adding or changing a target (a few seconds per target, no Vivado):

```sh
source env.sh
python3 -m unittest test.test_targets_contract -v
```

## Porting to another LiteX board

1. Start with that board's LiteX platform and SoC target; initialize clock/reset, CPU (if used), CSR bus, and memory.
2. Call `add_litenpu(self, mode="auto", ...)` after the relevant SoC buses/memory are ready. For SDRAM, NativePort is generally preferred for tensor traffic; provide a real memory interface for AXI systems.
3. Decide how host software will access CSRs, DMA memory, interrupts and cache maintenance. Export the needed device-tree or userspace metadata for Linux.
4. Build to a clean output directory and preserve `csr.csv`, the CSR JSON (`csr.json`/`soc.json`), and manifest artifacts. Satisfy the contract in [Adding a new board](#adding-a-new-board) (System Monitor constants, JTAG cable, and, for PCIe, the shared CSR map and a driver-matched device ID).
5. Compile a supported quantized model against that output directory, verify with the emulator/C runtime, then test the exact board path.

Treat the XC7K70T and Zynq target files as implementation examples: physical address offsets, cache policy, DMA address width, clocks, reset sequencing, and interrupt semantics must be set for the target system.

For SoC API details see [`../soc/README.md`](../soc/README.md); for deployment guides see [`../deploy/README.md`](../deploy/README.md).
