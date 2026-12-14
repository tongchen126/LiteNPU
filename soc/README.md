# LiteNPU SoC Integration

`litenpu.soc` connects the bus-independent tile engine to a LiteX SoC. Its main API is `add_litenpu(soc, ...)`, which constructs and registers a `LiteNPUCore`, selects a DMA interface, optionally wires an interrupt, and exports hardware capability/memory constants for downstream tools.

## Integration path

```text
LiteX SoCCore / SoCMini
   ├── 32-bit CSR bus ── LiteNPUCore CSRs, feature readback, optional IRQ
   └── selected DMA path
         ├── LiteDRAM NativePort reader/writer (recommended with SDRAM)
         ├── Wishbone reader/writer
         └── AXI4 master (PS DDR or PL memory integration)
                  ↓
               TileEngine
```

## Basic use

Call the helper after the SoC bus/CSR setup and after adding SDRAM if NativePort is desired:

```python
from litenpu.common import HWFeature
from litenpu.soc import add_litenpu

class MySoC(SoCCore):
    def __init__(self, platform, sys_clk_freq, **kwargs):
        SoCCore.__init__(self, platform, sys_clk_freq, **kwargs)
        # Add/configure SDRAM before this call if `mode="auto"` should pick NativePort.
        self.litenpu = add_litenpu(
            self,
            name="litenpu",
            mode="auto",
            features=HWFeature.CNN,
            tile_m=16, tile_n=16, tile_k=16,
            simd_k=8, lanes_n=8,
            onchip_arena_kb=64,
            with_irq=True,
        )
```

The helper returns the `LiteNPUCore`, so the target can expose it or connect board-specific logic. The integration requires 32-bit atomic CSR writes.

## API parameters

| Parameter | Default | Meaning |
|---|---:|---|
| `name` | `"litenpu"` | Module and CSR prefix. |
| `mode` | `"auto"` | `auto`, `native`, `wishbone`, or `axi`. Auto selects AXI when `m_axi` is supplied, otherwise NativePort when `soc.sdram` exists, otherwise Wishbone. |
| `tile_m`, `tile_n`, `tile_k` | `16` | Output tile dimensions and reduction depth. |
| `simd_k`, `lanes_n` | `8` | INT8 SIMD width and parallel output lanes. |
| `fifo_depth` | `32` | DMA buffering depth. |
| `features` | `HWFeature.CNN` | Feature bitmask/preset (`CORE_BASE`, `CNN`, `SEQ_TF`, `VIT`, `FULL`, or expression). |
| `supported_dtypes` | derived | Explicit dtype tuple override; normally let it derive from `features`. |
| `onchip_arena_kb` | `0` | On-chip activation scratchpad size in KiB. |
| `clock_domain` | `"sys"` | Engine clock domain. NativePort mode builds the LiteDRAM NativePort CDC path for a separate domain. |
| `npu_clk_freq` | inferred | Reported engine clock frequency; actual clock generation remains the target's responsibility. |
| `with_irq` | `False` | Add the engine interrupt to the SoC IRQ controller if enabled. |
| `m_axi`, `dma_bus_width`, `axi_id_width` | inferred | AXI master interface and bus options for `mode="axi"`. |
| `vram_bytes`, `mem_is_device_local`, `dma_phys_offset`, `phys_addr_width` | inferred | DMA address-space capacity and CPU-to-device address translation. |
| `w4_dsp_lanes`, `small_ram_style` | `"auto"` | Low-bit DSP mapping and inferred small synchronous RAM implementation. |
| `norm_max_row_bytes` | `4096` | Maximum row buffering for normalization/softmax. |
| `resize_max_pixel_bytes` | `1024` | Resize pixel-buffer capacity. |

Refer to the function signature and validation in `integration.py` for the full current API. Tile sizes must align to SIMD and DMA constraints. For NativePort production traffic, use dedicated read and write ports rather than routing tensor data solely over a narrow CSR/Wishbone path when the SoC exposes a DRAM crossbar.

## DMA and memory addressing

- **NativePort:** Request dedicated `mode="read"` and `mode="write"` ports from the LiteDRAM crossbar. The DMA uses byte offsets into DRAM. Convert CPU physical addresses using the target's exported `dma_phys_offset`: `dma_addr = cpu_phys_addr - dma_phys_offset`.
- **Wishbone:** useful for simple systems and small demonstrations. Its throughput is constrained by the Wishbone fabric and memory path.
- **AXI:** connect `m_axi_dma_*` to a memory port. Choose the address width, shared or device-local memory, and cache policy for the target. The [AXI export example](../targets/zynq_litenpu_axi.py) shows the interface wiring.
- **CDC:** a separate engine clock requires a corresponding generated clock and CDC-safe system reset. `add_litenpu()` adds the memory NativePort CDC path for native mode; the target must provide the clock domain.
- **Coherency:** DMA that bypasses CPU caches requires explicit synchronization at ownership boundaries. The C runtime/HAL provides cache and buffer sync hooks; do not assume arbitrary CPU caches are coherent with the tile DMA.

## Exported build contract

The helper exports constants such as `<NAME>_TILE_M/N/K`, `<NAME>_SIMD_K`, `<NAME>_LANES_N`, `<NAME>_DMA_BUS_WIDTH`, `<NAME>_FEATURE_MASK`, `<NAME>_DTYPE_MASK`, `<NAME>_NUM_ENGINES`, `<NAME>_ONCHIP_ARENA_BYTES`, clock-domain/frequency and DMA memory-address metadata. LiteX writes these to `csr.csv`; targets may also write `soc.json`.

The compiler, deployment bundle generator, driver initialization, and tests read those artifacts through `load_hw_config_from_dir()`. This is the boundary between target-specific board construction and reusable LiteNPU software. Preserve the generated CSR and manifest files alongside a bitstream/package bundle.

## Related SoC helpers

`LiteNPUCore` wraps the `TileEngine`, DMA adapter, CSR bank and optional engine-clock bridge. `MSIPulseRearmAdapter` and `VRAMDMABridge` in `pcie_bridge.py` are reusable PCIe-related integration helpers. The repository's PCIe and Zynq target scripts demonstrate example host-to-device memory, interrupt, AXI-Lite CSR, and AXI DMA wiring; their board and processor assumptions belong to those target examples, not to `add_litenpu()` itself.

## Board contract helpers

`board.py` holds the small helpers every board target calls so that shared firmware, drivers and host tools never hardcode a device family or board:

- `add_litenpu_sysmon_constants(soc, name="xadc")` copies the System Monitor conversion constants that LiteX exposes (`hwmon_*`, 7-Series XADC or UltraScale(+) SYSMON) into `soc.h` as `LITENPU_XADC_{TEMP_SCALE,TEMP_OFFSET,ADC_DIVISOR,VOLTAGE_SCALE,VOLTAGE_DIVISOR}`. The PCIe boot ROM refuses to build without them when an `xadc` bank exists.
- `add_litenpu_jtag_cable(soc, cable)` exports `LITENPU_JTAG_CABLE`; `deploy/build_hw.py` copies it into `hw_manifest.json` as `jtag_cable`, and every loader resolves the cable from there unless `--cable` is given.
- `litenpu_pcie_csr_map(board_gpio="switches")` returns the shared BAR0 CSR map pinned by `driver/kernel/bus/npu_pci.c`; only slot 14 (board GPIO) is named per board.

`test/test_targets_contract.py` checks every target against this contract.

See [`../targets/README.md`](../targets/README.md) for reference target selection and [`../core/README.md`](../core/README.md) for the compute datapath.
