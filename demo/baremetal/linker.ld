/*
 * This file is part of LiteXNN.
 *
 * Copyright (c) 2026 LiteXNN Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Bare-metal `main_ram` linker script for LiteXNN production demo (`demo_baremetal`).
 * Places `.text`, `.rodata`, `.init_array`, `.data`, and `.bss` in DDR `main_ram`
 * below `MAIN_RAM_BASE + 0x00200000` (2 MiB), leaving the upper DDR region free
 * for the NPU DMA BO arena, and places the CPU stack at the top of on-chip `sram`.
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
		/* Keep crt0 entry and trap/ISR vector at the start of main_ram. */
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
		PROVIDE(_ebss = .);
		PROVIDE(_end = .);
	} > main_ram
}

PROVIDE(_fstack = ORIGIN(sram) + LENGTH(sram));

PROVIDE(_fdata_rom = LOADADDR(.data));
PROVIDE(_edata_rom = LOADADDR(.data) + SIZEOF(.data));

ASSERT(_ebss <= ORIGIN(main_ram) + 0x00200000,
       "demo_baremetal firmware + static .bss exceeds 2 MiB DDR reservation (ORIGIN(main_ram) + 0x00200000)")
