#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Board-contract helpers shared by every LiteNPU board target (`targets/*.py`).

A board target describes board-specific hardware (clocks, memory, host link, pins); everything that
downstream tools, firmware and the kernel driver must know about it is published through the LiteX
output directory (`csr.csv` / `generated/soc.h`) and never re-typed by hand:

  - `add_litenpu_sysmon_constants()`: Xilinx System Monitor (7-Series XADC / UltraScale(+) SYSMON)
    raw-code to physical-unit conversion constants (`LITENPU_XADC_*`), taken from the LiteX core.
  - `add_litenpu_jtag_cable()`: `openFPGALoader` cable name (`LITENPU_JTAG_CABLE`).
  - `litenpu_pcie_csr_map()`: the single PCIe BAR0 CSR bank map pinned by `driver/kernel/bus/npu_pci.c`.
"""

# Xilinx System Monitor Constants ------------------------------------------------------------------

# (soc constant name, `XilinxSystemMonitor.expose_hwmon()` CSRConstant attribute).
_SYSMON_HWMON_CONSTANTS = (
    ("LITENPU_XADC_TEMP_SCALE",      "hwmon_temp_scale"),
    ("LITENPU_XADC_TEMP_OFFSET",     "hwmon_temp_offset"),
    ("LITENPU_XADC_ADC_DIVISOR",     "hwmon_temp_divisor"),
    ("LITENPU_XADC_VOLTAGE_SCALE",   "hwmon_voltage_scale"),
    ("LITENPU_XADC_VOLTAGE_DIVISOR", "hwmon_voltage_divisor"),
)


def add_litenpu_sysmon_constants(soc, name="xadc"):
    """Export the System Monitor conversion constants of `soc.<name>` as `LITENPU_XADC_*` SoC constants.

    Upstream LiteX already publishes these values as CSRConstants (`csr.csv` `xadc_hwmon_*`) via
    `XilinxSystemMonitor.expose_hwmon()`, but not into the generated `soc.h`. Firmware (e.g. the PCIe
    boot ROM) reads them from `soc.h`, so this helper copies the *same* values (single source of
    truth: the LiteX core, selected by the board's `S7SystemMonitor` / `USPSystemMonitor`):

        Temperature [degC] = code * LITENPU_XADC_TEMP_SCALE    / LITENPU_XADC_ADC_DIVISOR - LITENPU_XADC_TEMP_OFFSET    / 1000
        Voltage     [V]    = code * LITENPU_XADC_VOLTAGE_SCALE / LITENPU_XADC_VOLTAGE_DIVISOR / 1000

    Must be called after `soc.<name> = <SystemMonitor>()`. Returns the exported `{constant: value}`.
    """
    sysmon = getattr(soc, name, None)
    if sysmon is None:
        raise ValueError(
            f"add_litenpu_sysmon_constants(): SoC has no `{name}` System Monitor; instantiate "
            f"`soc.{name} = S7SystemMonitor()` / `USPSystemMonitor()` first (or skip this call)."
        )
    missing = [attr for _, attr in _SYSMON_HWMON_CONSTANTS if getattr(sysmon, attr, None) is None]
    if missing:
        raise ValueError(
            f"add_litenpu_sysmon_constants(): `soc.{name}` ({type(sysmon).__name__}) does not expose "
            f"the LiteX hwmon constants {missing}; it must derive from `XilinxSystemMonitor` and call "
            "`expose_hwmon()`."
        )
    exported = {}
    for const_name, attr in _SYSMON_HWMON_CONSTANTS:
        value = int(getattr(sysmon, attr).constant)
        soc.add_constant(const_name, value)
        exported[const_name] = value
    return exported

# JTAG Cable ---------------------------------------------------------------------------------------

def add_litenpu_jtag_cable(soc, cable):
    """Export the `openFPGALoader` cable of the board as string constant `LITENPU_JTAG_CABLE`.

    It lands in `csr.csv` (`litenpu_jtag_cable`) and `deploy/build_hw.py` copies it into
    `hw_manifest.json` (`jtag_cable`), so `deploy/transport.py` / `bench/run_hw_test.py` need no
    per-board `--cable` default. Not applicable to targets that are never loaded over JTAG.
    """
    if not isinstance(cable, str) or not cable.strip() or cable != cable.strip():
        raise ValueError(f"add_litenpu_jtag_cable(): invalid openFPGALoader cable name {cable!r}.")
    soc.add_constant("LITENPU_JTAG_CABLE", cable)

# PCIe BAR0 CSR Map --------------------------------------------------------------------------------

# One 0x800-byte CSR page per bank slot (LiteX default `csr_paging`); BAR0 offset = slot * page.
LITENPU_PCIE_CSR_PAGE_BYTES  = 0x800
# Slot of the board-specific GPIO bank ("switches" on XC7K70T, "buttons" on RK-XCKU5P).
LITENPU_PCIE_BOARD_GPIO_SLOT = 14

# Bank names by slot. `None` marks the board-GPIO slot. Pinned by `driver/kernel/bus/npu_pci.c`:
# core0 0x2000, pcie_dma0 0x2800, pcie_msi 0x3000, pcie_phy 0x3800, vram_dma 0x5800, extra cores
# `litenpu1..7` from 0x8000 with a 0x800 stride.
_LITENPU_PCIE_CSR_SLOTS = (
    "ctrl",            #  0: 0x0000
    "ddrphy",          #  1: 0x0800
    "identifier_mem",  #  2: 0x1000
    "leds",            #  3: 0x1800
    "litenpu",         #  4: 0x2000
    "pcie_dma0",       #  5: 0x2800
    "pcie_msi",        #  6: 0x3000
    "pcie_phy",        #  7: 0x3800
    "sdram",           #  8: 0x4000
    "timer0",          #  9: 0x4800
    "uart",            # 10: 0x5000
    "vram_dma",        # 11: 0x5800
    "xadc",            # 12: 0x6000
    "dna",             # 13: 0x6800
    None,              # 14: 0x7000 (board GPIO)
    "spiflash",        # 15: 0x7800
    "litenpu1",        # 16: 0x8000
    "litenpu2",        # 17: 0x8800
    "litenpu3",        # 18: 0x9000
    "litenpu4",        # 19: 0x9800
    "litenpu5",        # 20: 0xA000
    "litenpu6",        # 21: 0xA800
    "litenpu7",        # 22: 0xB000
)


def litenpu_pcie_csr_map(board_gpio="switches"):
    """Return the `{bank: slot}` LiteX `csr_map` shared by all LiteNPU PCIe targets.

    Only slot 14 is board specific (`board_gpio`: `"switches"` on XC7K70T, `"buttons"` on RK-XCKU5P);
    every other bank keeps its slot so one kernel driver / userspace backend serves every board.
    Use as `csr_map = litenpu_pcie_csr_map("switches")` in the `SoCCore` subclass body.
    """
    if not isinstance(board_gpio, str) or not board_gpio.isidentifier():
        raise ValueError(f"litenpu_pcie_csr_map(): invalid board GPIO bank name {board_gpio!r}.")
    if board_gpio in _LITENPU_PCIE_CSR_SLOTS:
        raise ValueError(f"litenpu_pcie_csr_map(): board GPIO bank `{board_gpio}` collides with a fixed bank.")
    return {
        (board_gpio if bank is None else bank): slot
        for slot, bank in enumerate(_LITENPU_PCIE_CSR_SLOTS)
    }
