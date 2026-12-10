/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * LiteX bare-metal `main_ram` linker script for the persistent LiteNPU scheduler firmware.
 */

INCLUDE generated/output_format.ld
ENTRY(_start)

__DYNAMIC = 0;

INCLUDE generated/regions.ld

SECTIONS
{
    .text :
    {
        . = ALIGN(64);
        _ftext = .;
        *crt0*(.text)
        KEEP(*crt0*(.text))
        KEEP(*(.text.isr))
        *(.text .stub .text.* .gnu.linkonce.t.*)
        . = ALIGN(64);
        _etext = .;
    } > main_ram

    .rodata :
    {
        . = ALIGN(64);
        _frodata = .;
        *(.rodata .rodata.* .gnu.linkonce.r.*)
        *(.rodata1)
        *(.srodata .srodata.*)
        *(.got .got.*)
        *(.toc .toc.*)
        FILL(0);
        . = ALIGN(64);
        _erodata = .;
    } > main_ram

    .preinit_array :
    {
        . = ALIGN(8);
        PROVIDE_HIDDEN (__preinit_array_start = .);
        KEEP(*(SORT(.preinit_array.*)))
        KEEP(*(.preinit_array))
        PROVIDE_HIDDEN (__preinit_array_end = .);
    } > main_ram

    .init_array :
    {
        . = ALIGN(8);
        PROVIDE_HIDDEN (__init_array_start = .);
        KEEP(*(SORT(.init_array.*)))
        KEEP(*(.init_array))
        KEEP(*(SORT(.ctors.*)))
        KEEP(*(.ctors))
        PROVIDE_HIDDEN (__init_array_end = .);
    } > main_ram

    .fini_array :
    {
        . = ALIGN(8);
        PROVIDE_HIDDEN (__fini_array_start = .);
        KEEP(*(SORT(.fini_array.*)))
        KEEP(*(.fini_array))
        KEEP(*(SORT(.dtors.*)))
        KEEP(*(.dtors))
        PROVIDE_HIDDEN (__fini_array_end = .);
    } > main_ram

    .data :
    {
        . = ALIGN(64);
        _fdata = .;
        *(.data .data.* .gnu.linkonce.d.*)
        *(.data1)
        _gp = ALIGN(16);
        *(.sdata .sdata.* .gnu.linkonce.s.*)
        FILL(0);
        . = ALIGN(64);
        _edata = .;
    } > main_ram

    .bss :
    {
        . = ALIGN(64);
        _fbss = .;
        *(.dynsbss)
        *(.sbss .sbss.* .gnu.linkonce.sb.*)
        *(.scommon)
        *(.dynbss)
        *(.bss .bss.* .gnu.linkonce.b.*)
        *(COMMON)
        . = ALIGN(64);
        _ebss = .;
        _end = .;
    } > main_ram
}

ASSERT(_ebss <= ORIGIN(main_ram) + 0x0003f000, "Firmware .bss exceeds +0x3f000 guard band before JobTable at +0x40000!")
ASSERT(_ebss <= ORIGIN(main_ram) + 0x00040000, "Firmware .bss overlaps JobTable at +0x40000!")

PROVIDE(_fstack = ORIGIN(sram) + LENGTH(sram));
PROVIDE(_fdata_rom = LOADADDR(.data));
PROVIDE(_edata_rom = LOADADDR(.data) + SIZEOF(.data));
