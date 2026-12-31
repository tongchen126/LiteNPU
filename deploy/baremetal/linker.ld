/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Bare-metal `main_ram` linker script for LiteNPU production demo (`demo_baremetal`).
 * Places `.text`, `.rodata`, `.init_array`, `.data`, and `.bss` in DDR `main_ram`
 * below `MAIN_RAM_BASE + 0x00200000` (2 MiB), leaving the upper DDR region free
 * for the NPU DMA BO arena. The CPU stack grows down from `_fstack` at the top of
 * that same 2 MiB DDR firmware reservation (`MAIN_RAM_BASE + 0x00200000`), which
 * stays disjoint from the DMA BO arena and any staged ONNX payload. The gap between
 * `_ebss` and `_fstack` is link-time guarded as the stack window (>= 64 KiB).
 */

INCLUDE generated/output_format.ld
ENTRY(_start)

__DYNAMIC = 0;

INCLUDE generated/regions.ld

SECTIONS
{
	.text : ALIGN(64)
	{
		_ftext = .;
		/* Keep crt0 entry and trap/ISR vector at the start of main_ram. */
		*crt0*(.text)
		KEEP(*crt0*(.text))
		KEEP(*(.text.isr))

		*(.text .stub .text.* .gnu.linkonce.t.*)
		. = ALIGN(64);
		_etext = .;
	} > main_ram

	.rodata : ALIGN(64)
	{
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

	/* Driver link-time registry tables: keep them read-only and explicitly placed
	   so GNU ld still emits the matching `__start_<name>`/`__stop_<name>` symbols. */
	litenpu_reg_backend_sync_caps :
	{
		KEEP(*(litenpu_reg_backend_sync_caps))
	} > main_ram

	litenpu_reg_platform_hooks :
	{
		KEEP(*(litenpu_reg_platform_hooks))
	} > main_ram

	litenpu_reg_platform_policies :
	{
		KEEP(*(litenpu_reg_platform_policies))
	} > main_ram

	litenpu_reg_backends :
	{
		KEEP(*(litenpu_reg_backends))
	} > main_ram

	.preinit_array : ALIGN(8)
	{
		PROVIDE_HIDDEN (__preinit_array_start = .);
		KEEP(*(SORT(.preinit_array.*)))
		KEEP(*(.preinit_array))
		PROVIDE_HIDDEN (__preinit_array_end = .);
	} > main_ram

	.init_array : ALIGN(8)
	{
		PROVIDE_HIDDEN (__init_array_start = .);
		KEEP(*(SORT(.init_array.*)))
		KEEP(*(.init_array))
		KEEP(*(SORT(.ctors.*)))
		KEEP(*(.ctors))
		PROVIDE_HIDDEN (__init_array_end = .);
	} > main_ram

	.fini_array : ALIGN(8)
	{
		PROVIDE_HIDDEN (__fini_array_start = .);
		KEEP(*(SORT(.fini_array.*)))
		KEEP(*(.fini_array))
		KEEP(*(SORT(.dtors.*)))
		KEEP(*(.dtors))
		PROVIDE_HIDDEN (__fini_array_end = .);
	} > main_ram

	/* Align the output section itself (not just `.` inside it) so its VMA/LMA
	   start equals `_fdata`; crt0 copies from `_fdata_rom = LOADADDR(.data)`. */
	.data : ALIGN(64)
	{
		_fdata = .;
		*(.data .data.* .gnu.linkonce.d.*)
		*(.data1)
		_gp = ALIGN(16);
		*(.sdata .sdata.* .gnu.linkonce.s.*)
		FILL(0);
		. = ALIGN(64);
		_edata = .;
	} > main_ram

	.bss : ALIGN(64)
	{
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

PROVIDE(_fstack = ORIGIN(main_ram) + 0x00200000);

PROVIDE(_fdata_rom = LOADADDR(.data));
PROVIDE(_edata_rom = LOADADDR(.data) + SIZEOF(.data));

ASSERT(_fdata == _fdata_rom,
       "demo_baremetal .data VMA must equal its LMA (_fdata == _fdata_rom) for the crt0 copy")

ASSERT(LENGTH(main_ram) > 0x00200000,
       "demo_baremetal main_ram must exceed the 2 MiB firmware + DDR stack reservation")

ASSERT(_ebss <= ORIGIN(main_ram) + 0x00200000,
       "demo_baremetal firmware + static .bss exceeds 2 MiB DDR reservation (ORIGIN(main_ram) + 0x00200000)")

ASSERT(_fstack >= _ebss + 0x00010000,
       "demo_baremetal DDR stack window (_ebss.._fstack) must be at least 64 KiB")
