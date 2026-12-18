# AGENTS.md — `targets/` Porting Guide

This directory contains **board SoC targets** (`targets/<board>_litenpu_*.py`). A target owns
*board facts only*: clocks/reset, CPU, memory controller, host link, pins, JTAG cable, System Monitor.
Compiler, runtime, scheduler firmware, deploy tools, benchmarks and the kernel driver consume its
**LiteX output directory** (`csr.csv`, `csr.json`/`soc.json`, `software/include/generated/soc.h`,
`gateware/`), **never the target module itself**.

> Read [`README.md`](./README.md) for the target catalog, common options and the rationale of the
> board contract. This file is the condensed, agent-facing checklist for adding a board.

---

## 1. Non-negotiable rules

1. **A new board is a new file under `targets/`** (plus optional tests/docs). If a change outside
   `targets/` seems required, stop and ask whether it is a genuine new ABI/board contract:
   - Allowed outside `targets/` (rare): new PCIe PHY family device IDs in
     `driver/kernel/bus/npu_pci.c`; new boot-ROM assumptions expressed via generated `soc.h` macros.
   - Forbidden: board-name conditionals (`if board == ...`) in `compiler/`, `core/`, `frontend/`,
     `soc/`, `software/`, `driver/`, `deploy/`, `bench/`; hardcoding board-specific scaling factors
     or memory maps downstream.
2. **Never import a target from downstream code** (`compiler/`, `core/`, `frontend/`, `soc/`,
   `software/`, `driver/`, `demo/`, `deploy/`, `bench/`, `test/`). Enforced by
   `test/test_soc_u7.py`. Targets **may** import each other (e.g. `*_riscv_linux.py` and `*_pcie.py`
   subclassing `*_baremetal.py`), but keep `if __name__ == "__main__": main()` guards.
3. **Board facts flow through LiteX outputs, not code**:
   - Constants: `soc.add_constant("LITENPU_...", ...)` → `csr.csv` + `soc.h`.
   - Hardware capabilities: `add_litenpu()` already exports tile geometry, `SIMD_K`, `LANES_N`,
     `DMA_BUS_WIDTH`, `FEATURE_MASK`, `DTYPE_MASK`, `NUM_ENGINES`, arena bytes, `VRAM_BYTES_*`,
     `MEM_IS_DEVICE_LOCAL`, `PHYS_ADDR_BITS`, `NPU_CLK_FREQ`, `HW_ABI_VERSION`.
4. **Use the contract helpers** in `litenpu.soc.board` (re-exported from `litenpu.soc`) instead of
   hand-copying values: `add_litenpu_sysmon_constants()`, `add_litenpu_jtag_cable()`,
   `litenpu_pcie_csr_map()`.
5. **CSR data width must be 32** (`csr_data_width=32`); `add_litenpu()` rejects anything else.
6. **No hardcoded workspace paths** in targets (no absolute home/workspace or temporary paths);
   resolve `litex-boards` platforms via Python imports, and keep generated artifacts under
   `build/` (or `$LITENPU_BUILD_DIR`).

---

## 2. Pick a template

| You want to build… | Copy / subclass | Notes |
|---|---|---|
| Embedded bare-metal SoC (VexRiscv + UART + scheduler FW) | `rk_xcku5p_litenpu_baremetal.py` or `xc7k70t_litenpu_baremetal.py` | Simplest template. `soc.litenpu` single core, `LITENPU_NUM_CORES`. |
| Linux-capable SoC (VexRiscvSMP + PLIC + `soc.json` for DTS) | `*_riscv_linux.py` | Subclass the board's bare-metal `LiteNPUSoC`, switch `cpu_type/cpu_variant`, wire `with_irq=True`. |
| PCIe endpoint card (BAR0 MMIO + DMA + MSI + boot ROM) | `*_pcie.py` | Requires `litepcie`; inherits the bar0 CSR map and boot-ROM embedding pattern. |
| Zynq / AXI IP exporter (RTL only, no board synthesis) | `zynq_litenpu_axi.py` | `mode="axi"`, `m_axi=`; exempt from the JTAG-cable contract. |

Platform source: reuse a `litex-boards` platform (`from litex_boards.platforms import <board>`). If
the board is not upstream, document the required platform module; do not assume a parent workspace
layout.

---

## 3. Porting steps

### Step 1 — Platform & clocking
- Instantiate `platform = <board>.Platform(toolchain=toolchain)`.
- Write a `_CRG` (LiteXModule) that derives `cd_sys` (usually 100 MHz), any memory PHY clocks
  (`cd_sys4x`, `cd_idelay`, …), and an optional asynchronous NPU clock `cd_npu` gated by
  `npu_clk_freq` (`0` or equal to `sys_clk_freq` ⇒ synchronous, no CDC). See `_CRG` in the RK-XCKU5P
  and XC7K70T bare-metal targets for the `USPMMCM` / `S7MMCM` + `BUFGCE_DIV` / reset-pipeline patterns.
- Add false-path constraints between unrelated clock domains (`cd_sys` ↔ `cd_npu` ↔ `cd_pcie`).
- Reset references: `SoCCore` expects `self.crg.cd_sys` etc.; follow the existing target's
  `self.crg = _CRG(...)` / `self.submodules.crg = ...` wiring.

### Step 2 — SoC core
```python
class LiteNPUSoC(SoCCore):
    def __init__(self, ..., **kwargs):
        kwargs.setdefault("cpu_type",     "vexriscv")
        kwargs.setdefault("cpu_variant",  "minimal")   # bare-metal; "linux" for SMP
        kwargs.setdefault("uart_name",    "serial")    # or "jtag_uart"
        kwargs.setdefault("csr_data_width", 32)
        kwargs.setdefault("l2_size",       0)          # NativePort bypasses L2; see §3
        SoCCore.__init__(self, platform, sys_clk_freq, **kwargs)
```
- Linux: `cpu_type="vexriscv_smp"`, `cpu_variant="linux"`, pick a pre-generated variant (no `sbt`).
  Prefer the 128-bit native-memory `Ldw128` cluster and adapt its I$/D$ native ports to a wider
  (e.g. 256-bit) LiteDRAM controller with target-local `LiteDRAMNativePortUpConverter`s (see
  `rk_xcku5p_litenpu_riscv_linux.py`); `VexRiscvSMP.wishbone_memory = True` (`--with-wishbone-memory`)
  remains an explicit Wishbone-memory fallback. Export `soc.json` (`--csr-json`) for Device Tree.
  This native CPU path is specific to the Linux VexRiscvSMP target; bare-metal and PCIe targets keep
  their VexRiscv Wishbone CPU memory, matching their XC7K70T counterparts (LiteNPU DMA stays on
  dedicated LiteDRAM NativePorts on all targets).
- IRQs: bare-metal uses `with_irq=True` / `--with-litenpu-irq`; Linux wires the core IRQ to PLIC;
  PCIe wraps `core.irq` with `MSIPulseRearmAdapter` and passes `msis={...}` to `add_pcie()`.

### Step 3 — Memory (VRAM)
- Prefer SDRAM with a dedicated `LiteDRAMNativePort` created via `self.sdram.crossbar.get_port(...)`
  — see `_add_ddr4()` in `rk_xcku5p_litenpu_baremetal.py` and the DDR2/PHY wiring in
  `xc7k70t_litenpu_baremetal.py`. Never put tensor DMA on 32-bit Wishbone in production
  (`~40–80 MiB/s`).
- Tune the LiteDRAM controller consistently across board targets via `controller_settings=ControllerSettings(...)`
  (`litedram.core.controller`). RK-XCKU5P's shared `_add_ddr4()` uses the XC7K70T tuning:
  `cmd_buffer_depth=16`, `cmd_buffer_buffered=False`, `read_time=128`, `write_time=64`,
  `refresh_postponing=4`, `with_auto_precharge=True`; keep `with_bandwidth=False` by default and
  `l2_size=0`.
- Pass the memory facts to `add_litenpu()`:
  `vram_bytes=<size>`, `mem_is_device_local=<bool>`, `phys_addr_width=<bits>`,
  `dma_phys_offset=<cpu_phys_addr - dma_addr, if they differ>`.
- `dma_phys_offset` satisfies `cpu_phys_addr = dma_addr + dma_phys_offset`. It is auto-inferred in
  `native` mode when `mem_is_device_local=False` from the `main_ram` region origin; set it
  explicitly when the target's memory map differs from the native port's byte 0 (e.g. CPU sees
  `0x40000000` while the native port starts at `0`).
- Keep `l2_size=0` on NativePort SoCs (NativePort bypasses the L2 cache; coherence is handled at
  CPU↔HW graph boundaries by software).

### Step 4 — Attach LiteNPU
Call `add_litenpu(self, ...)` **after** the buses/memory exist:
```python
core = add_litenpu(
    self,
    name                = "litenpu",           # "litenpu1".."litenpu7" for extra cores
    mode                = "auto",              # "native" (sdram), "wishbone", "axi"
    features            = features,            # HWFeature expr: CNN / SEQ_TF / VIT / FULL / ...
    tile_m/tile_n/tile_k= ...,
    simd_k/lanes_n      = ...,
    fifo_depth          = dma_fifo_depth,
    onchip_arena_kb     = onchip_arena_kb,
    clock_domain        = "npu" if has_npu_cd else "sys",
    npu_clk_freq        = eff_npu_freq,
    with_irq            = with_irq,
    vram_bytes          = vram_bytes,          # if memory is device-local
    mem_is_device_local = True/False,
)
```
- Geometry constraints enforced by the core: `tile_n % lanes_n == 0`; `tile_k` and `tile_n` multiples
  of `dma_bytes = DMA_BUS_WIDTH/8` (32 bytes for a 256-bit NativePort, 16 for 128-bit);
  `dma_bus_width % (simd_k * 8) == 0`. Target CLI defaults should match the port width
  (e.g. `--tile-n 32 --tile-k 32` for 256-bit).
- Multi-core: loop `core_idx in range(num_cores)`, name `litenpu` / `litenpuN`, expose
  `self.litenpu = cores[0]`, and `self.add_constant("LITENPU_NUM_CORES", num_cores)`.
- Never export `LITENPU_TILE_*` etc. by hand — `add_litenpu()` does it from the actual `cfg`.

### Step 5 — Board contract exports (required; checked by `test/test_targets_contract.py`)
1. **System Monitor** (if the SoC has an `xadc` bank):
   ```python
   from litex.soc.cores.xadc import S7SystemMonitor, USPSystemMonitor
   self.xadc = S7SystemMonitor()      # 7-Series; or USPSystemMonitor() on UltraScale+
   add_litenpu_sysmon_constants(self) # copies LiteX hwmon_* -> LITENPU_XADC_*
   ```
   Never hand-copy temperature/voltage factors; the helper reads the LiteX core.
2. **JTAG cable**:
   ```python
   _JTAG_CABLE = "ft2232"             # any openFPGALoader -c name (e.g. "digilent_hs2")
   add_litenpu_jtag_cable(self, _JTAG_CABLE)
   ```
   Tools (and `deploy/build_hw.py` → `hw_manifest.json`) pick it up automatically. If a target is
   never loaded over JTAG (the Zynq AXI exporter), add it with a reason to `_JTAG_CABLE_EXEMPT` in
   `test/test_targets_contract.py`.
3. **PCIe targets only** (see §4).

### Step 6 — Board I/O & optional blocks
- LEDs/LedChaser, buttons/switches, memory-mapped SPI flash, SD card, DNA: follow the existing
  `_add_board_io()` / `_add_spi_flash()` helpers and gate them behind target CLI flags.
- PCIe slot 14 is reserved for the board GPIO bank (`switches` on XC7K70T, `buttons` on RK-XCKU5P).

### Step 7 — CLI parser & `main()`
- Use `LiteXArgumentParser`; declare `choices=` **before** `help=`; keep `help=` columns aligned
  (the LiteX-Boards style scripts and `test/test_targets_contract.py` check this).
- Expose the standard options with the same names as existing targets: `--sys-clk-freq`,
  `--npu-clk-freq`, `--num-cores`, `--litenpu-mode`, `--features`, `--tile-m/n/k`, `--simd-k`,
  `--lanes-n`, `--dma-fifo-depth`, `--onchip-arena-kb`, `--phys-addr-width`, `--w4-dsp-lanes`,
  `--small-ram-style`, `--norm-max-row-bytes`, `--resize-max-pixel-bytes`, IRQ/board options,
  `--build/--no-compile/...`, `--output-dir`.
- End with:
  ```python
  if __name__ == "__main__":
      main()
  ```
- Write generated output under `build/` (e.g. `--output-dir build/<board>_<kind>`).

---

## 4. PCIe target specifics

- **BAR0 CSR map**: use the shared map so one kernel driver serves every board:
  ```python
  from litenpu.soc import litenpu_pcie_csr_map
  class LiteNPUPCIeSoC(SoCCore):
      csr_map = litenpu_pcie_csr_map(board_gpio="buttons")   # or "switches"
  ```
  Pinned banks: core0 `0x2000`, `pcie_dma0` `0x2800`, `pcie_msi` `0x3000`, `pcie_phy` `0x3800`,
  `vram_dma` `0x5800`, extra cores `0x8000+` in `0x800` steps; slot 14 (`0x7000`) is board GPIO.
- **BAR0 size**: 1 MiB (`bar0_size=0x10_0000`) and export
  `add_constant("LITENPU_PCIE_BAR0_BYTES", 0x10_0000)` and `add_constant("LITENPU_PCIE_LANES", nlanes)`.
- **PHY & device ID**: choose `S7PCIEPHY` (IDs `0x7020 + lanes`) or `USPPCIEPHY`
  (`gen2: 0x9020+lanes`, `gen3: 0x9030+lanes`, `gen4: 0x9040+lanes`). Enumeration happens before any
  CSR access, so the resulting ID must exist in `npu_pci_ids[]` of
  `driver/kernel/bus/npu_pci.c`; if a new PHY family/rate/lane count is missing, add its
  `NPU_PCI_DEV_*` define and `PCI_DEVICE()` entry there (this is the one legitimate driver edit for a
  new PCIe board, and `test_05_pcie_device_id_matched_by_driver` verifies it).
- **Host DMA path**: keep the PCIe DMA width fixed at 128-bit (16-byte aligned, what the driver
  expects). If the DDR NativePort is wider/narrower, bridge with `VRAMDMABridge` and a LiteDRAM port
  `data_width=dma_dw` (the crossbar inserts the converter). Device-local VRAM:
  `add_litenpu(mode="native", mem_is_device_local=True, vram_bytes=vram_bytes, ...)`.
- **MSI**: wrap each `core.irq` in `MSIPulseRearmAdapter(level_irq=core.irq,
  w1c_ack_stb=core.engine.irq_status, rearm_timeout_cycles=msi_rearm_cycles)` and pass
  `msis={"LITENPU": adapter.msi_pulse}` (plus per-core names) to `self.add_pcie(..., with_msi=True)`.
- **Boot ROM**: reuse `software/pcie_boot_rom/` (auto-compiled in `init_mems()` like the existing
  PCIe targets, embed via `get_mem_data(...)` + `init_rom`). Do **not** add board-specific `-D`
  flags or hardcode ADC/DDR wording in the ROM: it reads `LITENPU_XADC_*` and PCIe link-field
  masks from the generated `soc.h` (all guarded by `#ifdef`, so missing optional blocks are fine).
- `--with-standard-bios` should keep working as the fallback interactive BIOS path.

---

## 5. Validation (always run before asking for synthesis)

```sh
source env.sh

# 1) Fast elaboration (no Vivado, no software compile)
python3 targets/<board>_litenpu_<kind>.py --build --no-compile --output-dir build/<board>_<kind>

# 2) Full board contract across every targets/*.py
#    (parser style/alignment, SysMon constants, JTAG cable, PCIe CSR map/registers, PCIe device ID)
python3 -m unittest test.test_targets_contract -v

# 3) Decoupling guard (no downstream import of targets/)
python3 -m unittest \
  test.test_soc_u7.TestSoCU7.test_00_target_parser_style_alignment_and_strict_decoupling \
  test.test_soc_u7.TestSoCU7.test_00b_decoupling_guard_detects_all_coupling_forms -v

# 4) Optional: compile a model against THIS target's csr.csv
python3 compiler/cli.py --model <model_int8_qdq.onnx> \
  --hw-dir build/<board>_<kind> --output build/<model>.pkg.bin

# 5) Only after 1–4 pass: real gateware/bitstream build
python3 targets/<board>_litenpu_<kind>.py --build --output-dir build/<board>_<kind>
```

Before synthesis, run the **acceptance checklist**:

| Check | Where |
|---|---|
| Elaborates with `--build --no-compile` | command 1 |
| Parser style + aligned `help=` | contract test `test_00` |
| `add_litenpu()` geometry valid (no ValueError) | elaboration |
| SysMon: all five `LITENPU_XADC_*` in `soc.h`, equal to `xadc_hwmon_*` in `csr.csv` | contract test `test_02` |
| `LITENPU_JTAG_CABLE` in `csr.csv` + `soc.h` (or documented exemption) | contract test `test_03` |
| PCIe: banks/registers match `litenpu_pcie_csr_map()` and `NPU_PCI_*` in `npu_pci.c` | contract test `test_04` |
| PCIe: gateware device ID ∈ `npu_pci_ids[]` | contract test `test_05` |
| Zero downstream import of the new target | test_soc_u7 |
| Generated build dir has `csr.csv`, `csr.json`/`soc.json`, `software/include/generated/soc.h`, `gateware/` | manual check |
| No changes outside `targets/` except justified PHY IDs / docs / tests | `git diff --stat` |

For host-led bring-up after a bitstream exists, `deploy/build_hw.py` → `deploy/bundle.py` →
`bench/run_hw_test.py --load` use `jtag_cable` from the manifest; pass `--cable` only to override.

---

## 6. Common pitfalls

- **Wrong template for the host link**: bare-metal/Linux targets expose CPU-visible CSRs; PCIe/
  AXI targets expose host-MMIO. Do not mix `mode="native"` with `mem_is_device_local=True` unless
  the host actually addresses device-local memory (PCIe `VRAMDMABridge`).
- **NativePort base ≠ CPU base**: verify `dma_phys_offset` when `main_ram` base (`0x40000000` etc.) is
  not the native port's byte 0 (auto-inferred in `native` mode from `main_ram`, explicit override
  otherwise); otherwise the DMA engine reads the wrong physical range.
- **L2 cache left on**: `l2_size > 0` with NativePort adds latency without helping coherence; keep
  `l2_size=0` on native-mode targets and do cache maintenance at graph boundaries.
- **Hand-copied SysMon factors** (e.g. 503.975/4096): use `add_litenpu_sysmon_constants()`, and
  pick the right monitor class (`S7SystemMonitor` vs `USPSystemMonitor` for UltraScale+, which is
  10-bit with different scale/offset).
- **Copying a stale `csr_map` dict**: always call `litenpu_pcie_csr_map(...)` on PCIe targets;
  moving a bank breaks the kernel driver silently at runtime (the contract test catches it at
  elaboration).
- **Non-32-bit CSR data width**: rejected by `add_litenpu()`; if the platform defaults to 8/16, set
  `csr_data_width=32` in `kwargs.setdefault`.
- **Forgetting `--output-dir build/...`** or letting generated files land next to the target:
  pollutes `targets/` and breaks the workspace hygiene rule.
- **Linux main-memory on a wide NativePort**: `VexRiscvSMP` pre-generated netlists only cover up to
  `Ldw128` (there is no pre-generated `Ldw256`; selecting it requires `sbt`). The RK-XCKU5P Linux
  target defaults to the pre-generated 128-bit native-memory `Ldw128` cluster and adapts its I$/D$
  ports to the 256-bit DDR4 controller with target-local LiteDRAM-native up-converters;
  `--with-wishbone-memory` remains the prebuilt `_Ood_Wm` fallback while LiteNPU keeps its wider
  dedicated DMA ports. Bare-metal and PCIe VexRiscv targets keep their Wishbone CPU memory, matching
  their XC7K70T counterparts.
- **Asynchronous `cd_npu`**: forgetting the reset synchronizer, `BUFGCE`/clock constraints or the
  `LiteDRAMNativePortCDC` (or the `clock_domain` argument) leads to CDC failures at synthesis or
  silent data corruption.
- **Importing a sibling target helper from downstream** (e.g. `deploy/` importing
  `rk_xcku5p_litenpu_baremetal`) fails `test_soc_u7`; sharing between targets themselves is fine.

---

## 7. Where to look

| Topic | File |
|---|---|
| Target catalog, options, contract rationale | `targets/README.md` |
| Board-contract helpers (`sysmon`, `jtag_cable`, `pcie_csr_map`) | `soc/board.py`, re-exported by `soc/__init__.py` |
| `add_litenpu()` parameters, constants, mode selection, validation | `soc/integration.py` |
| Concrete board templates | `targets/rk_xcku5p_litenpu_*.py`, `targets/xc7k70t_litenpu_*.py`, `targets/zynq_litenpu_axi.py` |
| Contract test (what "done" means) | `test/test_targets_contract.py` |
| Decoupling guard | `test/test_soc_u7.py` |
| Shared PCIe boot ROM | `software/pcie_boot_rom/` |
| Kernel driver PCI IDs / pinned BAR0 map | `driver/kernel/bus/npu_pci.c` |
| Host tooling (bundle, transport, bench) | `deploy/`, `bench/` |
| Cross-board audit / architectural notes | `doc/20261214_xcku5p-port-hardware-agnosticism-audit.md` (local, `doc/` is gitignored) |
