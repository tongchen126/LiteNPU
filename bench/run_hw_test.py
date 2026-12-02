#!/usr/bin/env python3

#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
# Automated End-to-End LiteXNN On-Board Firmware Builder, SRAM Loader, SFL SerialBoot Uploader,
# and Bit-Exact Hardware Verification Runner on XC7K70T (Unit U7).
#

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import serial

_LITEXNN_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _LITEXNN_ROOT not in sys.path:
    sys.path.insert(0, _LITEXNN_ROOT)

from litexnn.common import HardwareConfig, LayerFlags
from litexnn.compiler.emulator import GoldenTileEmulator
from litexnn.compiler.frontend_onnx import quantize_input_nchw_to_nhwc
from litexnn.compiler.packer import compile_onnx_to_package
from litexnn.examples.mnist_int8.train_export import build_and_export_mnist_demo
from litexnn.software import get_include_dir, get_src_dir

# LiteX BIOS SerialBoot (SFL) Protocol Constants & CRC16-CCITT ------------------------------------

SFL_MAGIC_REQ   = b"sL5DdSMmkekro\n"
SFL_MAGIC_ACK   = b"z6IHG7cYDID6o\n"
SFL_CMD_ABORT   = 0x00
SFL_CMD_LOAD    = 0x01
SFL_CMD_JUMP    = 0x02
SFL_ACK_SUCCESS = b"K"
SFL_ACK_CRCERR  = b"C"
SFL_ACK_UNKNOWN = b"U"
SFL_ACK_ERROR   = b"E"

CRC16_TABLE = [
    0x0000, 0x1021, 0x2042, 0x3063, 0x4084, 0x50A5, 0x60C6, 0x70E7,
    0x8108, 0x9129, 0xA14A, 0xB16B, 0xC18C, 0xD1AD, 0xE1CE, 0xF1EF,
    0x1231, 0x0210, 0x3273, 0x2252, 0x52B5, 0x4294, 0x72F7, 0x62D6,
    0x9339, 0x8318, 0xB37B, 0xA35A, 0xD3BD, 0xC39C, 0xF3FF, 0xE3DE,
    0x2462, 0x3443, 0x0420, 0x1401, 0x64E6, 0x74C7, 0x44A4, 0x5485,
    0xA56A, 0xB54B, 0x8528, 0x9509, 0xE5EE, 0xF5CF, 0xC5AC, 0xD58D,
    0x3653, 0x2672, 0x1611, 0x0630, 0x76D7, 0x66F6, 0x5695, 0x46B4,
    0xB75B, 0xA77A, 0x9719, 0x8738, 0xF7DF, 0xE7FE, 0xD79D, 0xC7BC,
    0x48C4, 0x58E5, 0x6886, 0x78A7, 0x0840, 0x1861, 0x2802, 0x3823,
    0xC9CC, 0xD9ED, 0xE98E, 0xF9AF, 0x8948, 0x9969, 0xA90A, 0xB92B,
    0x5AF5, 0x4AD4, 0x7AB7, 0x6A96, 0x1A71, 0x0A50, 0x3A33, 0x2A12,
    0xDBFD, 0xCBDC, 0xFBBF, 0xEB9E, 0x9B79, 0x8B58, 0xBB3B, 0xAB1A,
    0x6CA6, 0x7C87, 0x4CE4, 0x5CC5, 0x2C22, 0x3C03, 0x0C60, 0x1C41,
    0xEDAE, 0xFD8F, 0xCDEC, 0xDDCD, 0xAD2A, 0xBD0B, 0x8D68, 0x9D49,
    0x7E97, 0x6EB6, 0x5ED5, 0x4EF4, 0x3E13, 0x2E32, 0x1E51, 0x0E70,
    0xFF9F, 0xEFBE, 0xDFDD, 0xCFFC, 0xBF1B, 0xAF3A, 0x9F59, 0x8F78,
    0x9188, 0x81A9, 0xB1CA, 0xA1EB, 0xD10C, 0xC12D, 0xF14E, 0xE16F,
    0x1080, 0x00A1, 0x30C2, 0x20E3, 0x5004, 0x4025, 0x7046, 0x6067,
    0x83B9, 0x9398, 0xA3FB, 0xB3DA, 0xC33D, 0xD31C, 0xE37F, 0xF35E,
    0x02B1, 0x1290, 0x22F3, 0x32D2, 0x4235, 0x5214, 0x6277, 0x7256,
    0xB5EA, 0xA5CB, 0x95A8, 0x8589, 0xF56E, 0xE54F, 0xD52C, 0xC50D,
    0x34E2, 0x24C3, 0x14A0, 0x0481, 0x7466, 0x6447, 0x5424, 0x4405,
    0xA7DB, 0xB7FA, 0x8799, 0x97B8, 0xE75F, 0xF77E, 0xC71D, 0xD73C,
    0x26D3, 0x36F2, 0x0691, 0x16B0, 0x6657, 0x7676, 0x4615, 0x5634,
    0xD94C, 0xC96D, 0xF90E, 0xE92F, 0x99C8, 0x89E9, 0xB98A, 0xA9AB,
    0x5844, 0x4865, 0x7806, 0x6827, 0x18C0, 0x08E1, 0x3882, 0x28A3,
    0xCB7D, 0xDB5C, 0xEB3F, 0xFB1E, 0x8BF9, 0x9BD8, 0xABBB, 0xBB9A,
    0x4A75, 0x5A54, 0x6A37, 0x7A16, 0x0AF1, 0x1AD0, 0x2AB3, 0x3A92,
    0xFD2E, 0xED0F, 0xDD6C, 0xCD4D, 0xBDAA, 0xAD8B, 0x9DE8, 0x8DC9,
    0x7C26, 0x6C07, 0x5C64, 0x4C45, 0x3CA2, 0x2C83, 0x1CE0, 0x0CC1,
    0xEF1F, 0xFF3E, 0xCF5D, 0xDF7C, 0xAF9B, 0xBFBA, 0x8FD9, 0x9FF8,
    0x6E17, 0x7E36, 0x4E55, 0x5E74, 0x2E93, 0x3EB2, 0x0ED1, 0x1EF0,
]

ANSI_RE   = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
PROMPT_RE = re.compile(r"litex[^>]*>\s*$")


def sfl_crc16(data: bytes) -> int:
    crc = 0
    for b in data:
        crc = CRC16_TABLE[((crc >> 8) ^ b) & 0xFF] ^ (crc << 8)
    return crc & 0xFFFF


def encode_sfl_frame(cmd: int, payload: bytes) -> bytes:
    if len(payload) > 255:
        raise ValueError(f"SFL payload exceeds 255 bytes ({len(payload)}).")
    body = bytes([cmd]) + payload
    crc  = sfl_crc16(body)
    return bytes([len(payload)]) + crc.to_bytes(2, "big") + body


def strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


def parse_csr_csv(csr_csv_path: Path) -> tuple[dict, dict]:
    csrs      = {}
    constants = {}
    with open(csr_csv_path, "r", encoding="utf-8") as f:
        reader = csv.reader(line for line in f if line.strip() and not line.startswith("#"))
        for row in reader:
            if len(row) < 3:
                continue
            kind, name, val = row[0], row[1], row[2]
            if kind == "csr_register":
                csrs[name] = int(val, 16)
            elif kind == "constant":
                try:
                    constants[name] = int(val, 0)
                except ValueError:
                    constants[name] = val
    return csrs, constants


# Firmware Templates (All Sections `.rodata`/`.data`/`.bss` in `main_ram`) -------------------------

LINKER_LD_TEMPLATE = """\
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

PROVIDE(_fstack = ORIGIN(sram) + LENGTH(sram));
PROVIDE(_fdata_rom = LOADADDR(.data));
PROVIDE(_edata_rom = LOADADDR(.data) + SIZEOF(.data));
"""


FIRMWARE_MAKEFILE_TEMPLATE = """\
BUILD_DIR = {build_dir}
LITEXNN_INC = {litexnn_inc}
LITEXNN_SRC = {litexnn_src}

include $(BUILD_DIR)/software/include/generated/variables.mak
include $(SOC_DIRECTORY)/software/common.mak

CFLAGS += -I$(LITEXNN_INC) -I. -O2 -Werror

OBJECTS = crt0.o litexnn_runtime.o litexnn_ops_cpu.o litexnn_loader.o litexnn_hal_litex.o main.o

COMMA = ,
REGULAR_LIBS = $(filter-out $(ALWAYS_LINK_LIBS),$(LIBS))
ALWAYS_LINK_LIBFLAGS = $(if $(ALWAYS_LINK_LIBS),-Wl$(COMMA)--whole-archive $(ALWAYS_LINK_LIBS:lib%=-l%) -Wl$(COMMA)--no-whole-archive)

all: litexnn_fw.bin

%.bin: %.elf
\t$(OBJCOPY) -O binary $< $@
\tchmod -x $@

litexnn_fw.elf: $(OBJECTS)
\t$(CC) $(LDFLAGS) -T linker.ld -N -o $@ \\
\t\t$(OBJECTS) \\
\t\t$(PACKAGES:%=-L$(BUILD_DIR)/software/%) \\
\t\t-Wl,--start-group \\
\t\t$(REGULAR_LIBS:lib%=-l%) \\
\t\t$(ALWAYS_LINK_LIBFLAGS) \\
\t\t-Wl,--end-group \\
\t\t-Wl,--gc-sections \\
\t\t-Wl,-Map,$@.map
\tchmod -x $@

-include $(OBJECTS:.o=.d)

VPATH = $(LITEXNN_SRC):$(BIOS_DIRECTORY):$(CPU_DIRECTORY)

%.o: %.c
\t$(compile)

%.o: %.S
\t$(assemble)

clean:
\t$(RM) $(OBJECTS) *.d litexnn_fw.elf litexnn_fw.bin litexnn_fw.elf.map

.PHONY: all clean
"""


FIRMWARE_MAIN_C = """\
/*
 * LiteXNN Bare-Metal On-Board Verification Firmware (Unit U7).
 *
 * Executes both MNIST MLP and MNIST CNN INT8 QDQ packages on the physical XC7K70T
 * TileEngine + 128-bit LiteDRAMNativePort TensorDMA, verifying 100% 0-ULP bit-exact
 * equality against Unit U3 GoldenTileEmulator and reporting cycle-accurate telemetry.
 */

#include <stdint.h>
#include <stdio.h>

#include <generated/csr.h>
#include <generated/mem.h>
#include <generated/soc.h>
#include <irq.h>
#include <libbase/uart.h>
#include <system.h>

#include "litexnn_runtime.h"
#include "hw_test_vectors.h"

static uint8_t           g_mlp_arena[MLP_ARENA_BYTES] __attribute__((aligned(64)));
static uint8_t           g_cnn_arena[CNN_ARENA_BYTES] __attribute__((aligned(64)));
static int8_t            g_out_buf[64]                __attribute__((aligned(64)));
static litexnn_context_t g_ctx                        __attribute__((aligned(64)));

static void timer_start_countdown(void)
{
    timer0_en_write(0);
    timer0_reload_write(0);
    timer0_load_write(0xFFFFFFFFu);
    timer0_en_write(1);
    timer0_update_value_write(1);
}

static inline uint32_t timer_read_value(void)
{
    timer0_update_value_write(1);
    return timer0_value_read();
}

typedef struct {
    int      init_rc;
    int      run_rc;
    uint32_t samples;
    uint32_t checked_bytes;
    uint32_t byte_mismatches;
    uint32_t max_abs_diff;
    uint32_t u3_top1_matches;
    uint32_t label_matches;
    uint64_t total_cpu_cycles;
    uint64_t total_hw_cycles;
    uint64_t total_hw_stall_cycles;
    uint32_t tile_dispatches_per_inf;
    uint32_t cache_syncs_per_inf;
    uint32_t hw_layers;
    uint32_t cpu_layers;
} model_eval_summary_t;

static void evaluate_model(
    const char           *tag,
    const uint8_t        *pkg,
    size_t                pkg_len,
    uint8_t              *arena,
    size_t                arena_len,
    const int8_t          inputs[][HW_TEST_INPUT_BYTES],
    const int8_t          expected[][HW_TEST_OUTPUT_BYTES],
    const uint8_t        *labels,
    uint32_t              max_k_chunk,
    model_eval_summary_t *out)
{
    litexnn_memset(out, 0, sizeof(*out));
    out->samples = HW_TEST_NUM_SAMPLES;

    litexnn_hal_reset_perf();
    out->init_rc = litexnn_init(&g_ctx, pkg, pkg_len, arena, arena_len);
    if (out->init_rc != LITEXNN_OK) {
        printf("[MODEL_ERR] model=%s stage=init rc=%d\\n", tag, out->init_rc);
        return;
    }
    if (max_k_chunk > 0u) {
        litexnn_set_max_k_chunk(&g_ctx, max_k_chunk);
    }

    for (uint32_t s = 0; s < HW_TEST_NUM_SAMPLES; ++s) {
        litexnn_memset(g_out_buf, 0x5A, sizeof(g_out_buf));

        timer_start_countdown();
        uint32_t t0 = timer_read_value();
        int rc = litexnn_run(&g_ctx, inputs[s], g_out_buf);
        uint32_t t1 = timer_read_value();
        uint32_t elapsed = t0 - t1;

        if (rc != LITEXNN_OK) {
            out->run_rc = rc;
            printf("[MODEL_ERR] model=%s stage=run sample=%lu rc=%d\\n",
                   tag, (unsigned long)s, rc);
            return;
        }

        litexnn_run_stats_t st;
        litexnn_get_last_stats(&g_ctx, &st);
        out->total_cpu_cycles      += (uint64_t)elapsed;
        out->total_hw_cycles       += st.hw_cycles;
        out->total_hw_stall_cycles += st.hw_stall_cycles;
        out->tile_dispatches_per_inf = st.tile_dispatches;
        out->cache_syncs_per_inf     = st.cache_sync_count;
        out->hw_layers               = st.hw_layers;
        out->cpu_layers              = st.cpu_layers;

        for (uint32_t j = 0; j < HW_TEST_OUTPUT_BYTES; ++j) {
            int32_t got = (int32_t)g_out_buf[j];
            int32_t exp = (int32_t)expected[s][j];
            int32_t diff = (got >= exp) ? (got - exp) : (exp - got);
            out->checked_bytes++;
            if (diff != 0) {
                out->byte_mismatches++;
                if ((uint32_t)diff > out->max_abs_diff) {
                    out->max_abs_diff = (uint32_t)diff;
                }
            }
        }

        uint32_t pred_hw = litexnn_argmax_1d_i8(g_out_buf, HW_TEST_OUTPUT_BYTES);
        uint32_t pred_u3 = litexnn_argmax_1d_i8(expected[s], HW_TEST_OUTPUT_BYTES);
        if (pred_hw == pred_u3) {
            out->u3_top1_matches++;
        }
        if (pred_hw == (uint32_t)labels[s]) {
            out->label_matches++;
        }
    }

    printf("[MODEL_RESULT] {\\"model\\":\\"%s\\",\\"max_k_chunk\\":%lu,"
           "\\"samples\\":%lu,\\"checked_bytes\\":%lu,\\"mismatches\\":%lu,\\"max_abs_diff\\":%lu,"
           "\\"u3_top1_matches\\":%lu,\\"label_matches\\":%lu,"
           "\\"total_cpu_cycles\\":%llu,\\"total_hw_cycles\\":%llu,\\"total_hw_stall_cycles\\":%llu,"
           "\\"tile_dispatches_per_inf\\":%lu,\\"cache_syncs_per_inf\\":%lu,"
           "\\"hw_layers\\":%lu,\\"cpu_layers\\":%lu}\\n",
           tag,
           (unsigned long)max_k_chunk,
           (unsigned long)out->samples,
           (unsigned long)out->checked_bytes,
           (unsigned long)out->byte_mismatches,
           (unsigned long)out->max_abs_diff,
           (unsigned long)out->u3_top1_matches,
           (unsigned long)out->label_matches,
           (unsigned long long)out->total_cpu_cycles,
           (unsigned long long)out->total_hw_cycles,
           (unsigned long long)out->total_hw_stall_cycles,
           (unsigned long)out->tile_dispatches_per_inf,
           (unsigned long)out->cache_syncs_per_inf,
           (unsigned long)out->hw_layers,
           (unsigned long)out->cpu_layers);
}

int main(void)
{
#ifdef CONFIG_CPU_HAS_INTERRUPT
    irq_setmask(0);
    irq_setie(1);
#endif
    uart_init();

    printf("\\n[LITEXNN_HW_TEST_START]\\n");
    printf("[ADDR_CHECK] mlp_pkg=0x%08lx mlp_arena=0x%08lx cnn_pkg=0x%08lx cnn_arena=0x%08lx main_ram=0x%08lx\\n",
           (unsigned long)(uintptr_t)g_mlp_pkg,
           (unsigned long)(uintptr_t)g_mlp_arena,
           (unsigned long)(uintptr_t)g_cnn_pkg,
           (unsigned long)(uintptr_t)g_cnn_arena,
           (unsigned long)MAIN_RAM_BASE);

    litexnn_hw_caps_t caps;
    int caps_rc = litexnn_hal_read_caps(&caps);
    uint32_t raw_caps0 = litexnn_engine_caps0_read();
    uint32_t raw_caps1 = litexnn_engine_caps1_read();
    uint32_t raw_dmask = litexnn_engine_dtype_mask_read();

    printf("[HW_CAPS] {\\"rc\\":%d,\\"caps0\\":\\"0x%08lx\\",\\"caps1\\":\\"0x%08lx\\","
           "\\"dtype_mask\\":\\"0x%08lx\\",\\"abi\\":%u,\\"tile_m\\":%u,\\"tile_n\\":%u,"
           "\\"tile_k\\":%u,\\"simd_k\\":%u,\\"lanes_n\\":%u,\\"dma_bytes\\":%u,\\"num_engines\\":%u}\\n",
           caps_rc,
           (unsigned long)raw_caps0,
           (unsigned long)raw_caps1,
           (unsigned long)raw_dmask,
           (unsigned)caps.abi_version,
           (unsigned)caps.tile_m,
           (unsigned)caps.tile_n,
           (unsigned)caps.tile_k,
           (unsigned)caps.simd_k,
           (unsigned)caps.lanes_n,
           (unsigned)caps.dma_bytes,
           (unsigned)caps.num_engines);

    model_eval_summary_t mlp_res;
    model_eval_summary_t cnn_res;
    model_eval_summary_t cnn_multik_res;

    evaluate_model(
        "mnist_mlp",
        g_mlp_pkg, MLP_PKG_LEN,
        g_mlp_arena, sizeof(g_mlp_arena),
        g_mlp_inputs, g_mlp_expected, g_mlp_labels,
        0u, &mlp_res
    );

    evaluate_model(
        "mnist_cnn",
        g_cnn_pkg, CNN_PKG_LEN,
        g_cnn_arena, sizeof(g_cnn_arena),
        g_cnn_inputs, g_cnn_expected, g_cnn_labels,
        0u, &cnn_res
    );

    evaluate_model(
        "mnist_cnn_multik32",
        g_cnn_pkg, CNN_PKG_LEN,
        g_cnn_arena, sizeof(g_cnn_arena),
        g_cnn_inputs, g_cnn_expected, g_cnn_labels,
        32u, &cnn_multik_res
    );

    uint32_t total_checked = mlp_res.checked_bytes + cnn_res.checked_bytes + cnn_multik_res.checked_bytes;
    uint32_t total_mismatches = mlp_res.byte_mismatches + cnn_res.byte_mismatches + cnn_multik_res.byte_mismatches;
    int all_ok = (caps_rc == LITEXNN_OK) &&
                 (mlp_res.init_rc == LITEXNN_OK) && (mlp_res.run_rc == LITEXNN_OK) &&
                 (cnn_res.init_rc == LITEXNN_OK) && (cnn_res.run_rc == LITEXNN_OK) &&
                 (cnn_multik_res.init_rc == LITEXNN_OK) && (cnn_multik_res.run_rc == LITEXNN_OK) &&
                 (total_mismatches == 0u) && (total_checked == (3u * HW_TEST_NUM_SAMPLES * HW_TEST_OUTPUT_BYTES));

    if (all_ok) {
        printf("[LITEXNN_HW_PASS] checked_bytes=%lu mismatches=0\\n", (unsigned long)total_checked);
    } else {
        printf("[LITEXNN_HW_FAIL] checked_bytes=%lu mismatches=%lu\\n",
               (unsigned long)total_checked, (unsigned long)total_mismatches);
    }

    printf("[LITEXNN_HW_TEST_DONE]\\n");
    uart_sync();

    /* Any subsequent UART character reboots cleanly back into LiteX BIOS for repeatable runs. */
    for (;;) {
        if (uart_read_nonblock()) {
            (void)uart_read();
            ctrl_reset_write(1);
        }
    }
    return 0;
}
"""


# C Array Formatting Helpers -----------------------------------------------------------------------

def _format_u8_array(name: str, data: bytes, aligned: bool = True) -> str:
    align_attr = " __attribute__((aligned(64)))" if aligned else ""
    lines = [f"static const uint8_t {name}[{len(data)}]{align_attr} = {{"]
    for i in range(0, len(data), 16):
        chunk = data[i : i + 16]
        comma = "," if (i + 16) < len(data) else ""
        lines.append("    " + ", ".join(f"0x{b:02x}" for b in chunk) + comma)
    lines.append("};")
    return "\n".join(lines)


def _format_i8_2d_array(name: str, arr: np.ndarray) -> str:
    arr_i8 = np.ascontiguousarray(arr, dtype=np.int8)
    rows, cols = arr_i8.shape
    lines = [f"static const int8_t {name}[{rows}][{cols}] __attribute__((aligned(64))) = {{"]
    for r in range(rows):
        row_vals = [int(v) for v in arr_i8[r]]
        lines.append("    {")
        for c in range(0, cols, 16):
            chunk = row_vals[c : c + 16]
            comma = "," if (c + 16) < cols else ""
            lines.append("        " + ", ".join(str(v) for v in chunk) + comma)
        row_comma = "," if (r + 1) < rows else ""
        lines.append("    }" + row_comma)
    lines.append("};")
    return "\n".join(lines)


def _compute_model_ops(compiled) -> dict:
    logical_macs = 0
    padded_macs  = 0
    for ldesc in compiled.lowered.layer_descs:
        if LayerFlags.HW_ACCELERATED in LayerFlags(ldesc.flags):
            m_log = int(ldesc.out_h) * int(ldesc.out_w)
            kh    = (int(ldesc.kernel_packed) >> 12) & 0xF
            kw    = (int(ldesc.kernel_packed) >> 8) & 0xF
            k_log = (kh * kw * int(ldesc.in_c)) if (kh > 0 and kw > 0) else int(ldesc.in_c)
            n_log = int(ldesc.out_c)
            logical_macs += m_log * n_log * k_log
            padded_macs  += int(ldesc.m_padded) * int(ldesc.n_padded) * int(ldesc.k_padded)
    return {
        "logical_macs_per_inf": logical_macs,
        "logical_ops_per_inf":  2 * logical_macs,
        "padded_macs_per_inf":  padded_macs,
        "padded_ops_per_inf":   2 * padded_macs,
    }


def prepare_and_build_hw_firmware(
    build_dir: Path,
    work_dir: Path,
    hw_cfg: HardwareConfig,
    num_samples: int = 16,
    n_train: int = 1200,
    epochs: int = 6,
    seed: int = 42,
) -> dict:
    """Compile MNIST MLP + CNN INT8 QDQ packages, emit golden vectors, and build `litexnn_fw.bin`."""
    build_dir = build_dir.resolve()
    work_dir  = work_dir.resolve()
    fw_dir    = work_dir / "firmware"
    fw_dir.mkdir(parents=True, exist_ok=True)

    models_meta = {}
    vectors     = {}

    for arch in ("mlp", "cnn"):
        arch_dir = work_dir / "models" / arch
        u0_rep   = build_and_export_mnist_demo(
            output_dir           = str(arch_dir),
            arch                 = arch,
            n_train              = n_train,
            n_test               = max(100, num_samples * 2),
            epochs               = epochs,
            calib_samples        = min(128, n_train),
            activation_symmetric = False,
            per_channel          = True,
            golden_samples       = num_samples,
            seed                 = seed,
        )

        pkg_path  = arch_dir / f"mnist_{arch}.pkg.bin"
        chdr_path = arch_dir / f"model_{arch}_pkg.h"
        meta_path = arch_dir / f"mnist_{arch}_meta.json"
        compiled  = compile_onnx_to_package(
            u0_rep["int8_qdq_onnx_path"],
            hw_config             = hw_cfg,
            output_pkg_path       = str(pkg_path),
            output_c_header_path  = str(chdr_path),
            output_meta_json_path = str(meta_path),
            c_symbol_name         = f"litexnn_{arch}_pkg",
        )

        emu        = GoldenTileEmulator(compiled.pkg_bytes)
        golden_npz = np.load(u0_rep["golden_npz_path"])
        x_fp32     = golden_npz["inputs_fp32"][:num_samples]
        y_labels   = golden_npz["labels_i64"][:num_samples].astype(np.uint8)

        in_q_list  = []
        exp_q_list = []
        for idx in range(num_samples):
            q_nhwc = quantize_input_nchw_to_nhwc(
                x_fp32[idx : idx + 1],
                compiled.lowered.input_scale,
                compiled.lowered.input_zp,
            ).reshape(-1)
            u3_out = emu.run(q_nhwc).reshape(-1)
            in_q_list.append(q_nhwc)
            exp_q_list.append(u3_out)

        in_q_arr  = np.stack(in_q_list, axis=0)
        exp_q_arr = np.stack(exp_q_list, axis=0)
        u3_acc    = float((exp_q_arr.argmax(axis=1) == y_labels).mean())

        ops_info = _compute_model_ops(compiled)
        models_meta[arch] = {
            "u0_fp32_accuracy":     u0_rep["fp32_accuracy"],
            "u0_int8_qdq_accuracy": u0_rep["int8_qdq_accuracy"],
            "u3_sample_accuracy":   round(u3_acc, 4),
            "pkg_bytes":            len(compiled.pkg_bytes),
            "arena_bytes":          compiled.header.arena_bytes,
            "num_layers":           compiled.header.num_layers,
            **ops_info,
        }
        vectors[arch] = {
            "pkg_bytes":   compiled.pkg_bytes,
            "arena_bytes": compiled.header.arena_bytes,
            "inputs_i8":   in_q_arr,
            "expected_i8": exp_q_arr,
            "labels_u8":   y_labels,
        }

    hdr_lines = [
        "/* Auto-generated by bench/run_hw_test.py */",
        "#ifndef HW_TEST_VECTORS_H",
        "#define HW_TEST_VECTORS_H",
        "",
        "#include <stdint.h>",
        "",
        f"#define HW_TEST_NUM_SAMPLES  {num_samples}u",
        "#define HW_TEST_INPUT_BYTES  784u",
        "#define HW_TEST_OUTPUT_BYTES 10u",
        f"#define MLP_PKG_LEN          {len(vectors['mlp']['pkg_bytes'])}u",
        f"#define MLP_ARENA_BYTES      {vectors['mlp']['arena_bytes']}u",
        f"#define CNN_PKG_LEN          {len(vectors['cnn']['pkg_bytes'])}u",
        f"#define CNN_ARENA_BYTES      {vectors['cnn']['arena_bytes']}u",
        "",
        _format_u8_array("g_mlp_pkg", vectors["mlp"]["pkg_bytes"], aligned=True),
        "",
        _format_i8_2d_array("g_mlp_inputs", vectors["mlp"]["inputs_i8"]),
        "",
        _format_i8_2d_array("g_mlp_expected", vectors["mlp"]["expected_i8"]),
        "",
        _format_u8_array("g_mlp_labels", vectors["mlp"]["labels_u8"].tobytes(), aligned=False),
        "",
        _format_u8_array("g_cnn_pkg", vectors["cnn"]["pkg_bytes"], aligned=True),
        "",
        _format_i8_2d_array("g_cnn_inputs", vectors["cnn"]["inputs_i8"]),
        "",
        _format_i8_2d_array("g_cnn_expected", vectors["cnn"]["expected_i8"]),
        "",
        _format_u8_array("g_cnn_labels", vectors["cnn"]["labels_u8"].tobytes(), aligned=False),
        "",
        "#endif /* HW_TEST_VECTORS_H */",
        "",
    ]

    (fw_dir / "hw_test_vectors.h").write_text("\n".join(hdr_lines), encoding="utf-8")
    (fw_dir / "linker.ld").write_text(LINKER_LD_TEMPLATE, encoding="utf-8")
    (fw_dir / "main.c").write_text(FIRMWARE_MAIN_C, encoding="utf-8")
    (fw_dir / "Makefile").write_text(
        FIRMWARE_MAKEFILE_TEMPLATE.format(
            build_dir   = str(build_dir),
            litexnn_inc = get_include_dir(),
            litexnn_src = get_src_dir(),
        ),
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PATH"] = f"/root/conda_envs/litexR1/bin:{env.get('PATH', '')}"
    subprocess.run(["make", "-C", str(fw_dir), "clean"], env=env, check=True)
    subprocess.run(["make", "-C", str(fw_dir), "all"], env=env, check=True)

    elf_path = fw_dir / "litexnn_fw.elf"
    bin_path = fw_dir / "litexnn_fw.bin"
    return {
        "firmware_dir": str(fw_dir),
        "elf_path":     str(elf_path),
        "bin_path":     str(bin_path),
        "bin_bytes":    bin_path.stat().st_size,
        "models_meta":  models_meta,
    }


# SerialBoot Uploader & Live Hardware Runner -------------------------------------------------------

def sync_bios_prompt(ser: serial.Serial, timeout: float = 20.0) -> str:
    """Synchronize with LiteX BIOS `litex>` prompt (triggers clean reboot if previous FW is idle)."""
    ser.reset_input_buffer()
    ser.write(b"\r\n")
    ser.flush()

    buf      = ""
    deadline = time.monotonic() + timeout
    next_cr  = time.monotonic() + 2.5
    while time.monotonic() < deadline:
        chunk = ser.read(ser.in_waiting or 1)
        if chunk:
            buf += chunk.decode("utf-8", errors="replace")
            clean = strip_ansi(buf)
            if PROMPT_RE.search(clean):
                return clean
        elif time.monotonic() >= next_cr:
            ser.write(b"\r\n")
            ser.flush()
            next_cr = time.monotonic() + 2.5
    raise TimeoutError(f"Timed out waiting for LiteX BIOS prompt. Tail:\n{strip_ansi(buf)[-600:]}")


def upload_and_boot_sfl(
    ser: serial.Serial,
    fw_bytes: bytes,
    load_addr: int = 0x40000000,
    chunk_size: int = 240,
) -> float:
    """Upload `fw_bytes` to `load_addr` via LiteX BIOS `serialboot` (SFL) and jump to `load_addr`."""
    ser.reset_input_buffer()
    ser.write(b"serialboot\r\n")
    ser.flush()

    # Wait for `sL5DdSMmkekro\n` and respond immediately within BIOS's 250 ms ACK window.
    rx_window = bytearray()
    deadline  = time.monotonic() + 6.0
    matched   = False
    while time.monotonic() < deadline:
        b = ser.read(1)
        if b:
            rx_window.extend(b)
            if rx_window.endswith(SFL_MAGIC_REQ):
                ser.write(SFL_MAGIC_ACK)
                ser.flush()
                matched = True
                break
    if not matched:
        raise RuntimeError(
            f"Did not receive SFL_MAGIC_REQ from BIOS. Received: {bytes(rx_window[-120:])!r}"
        )

    def send_frame_checked(cmd: int, payload: bytes, retries: int = 8) -> None:
        pkt = encode_sfl_frame(cmd, payload)
        for attempt in range(retries):
            ser.write(pkt)
            ser.flush()
            ack = ser.read(1)
            if ack == SFL_ACK_SUCCESS:
                return
            if ack == SFL_ACK_CRCERR:
                continue
            raise RuntimeError(
                f"SFL frame cmd=0x{cmd:02x} failed on attempt {attempt + 1}: reply={ack!r}"
            )
        raise RuntimeError(f"SFL frame cmd=0x{cmd:02x} exceeded {retries} CRC retries.")

    old_timeout = ser.timeout
    ser.timeout = 1.5
    t0 = time.monotonic()
    try:
        for off in range(0, len(fw_bytes), chunk_size):
            piece   = fw_bytes[off : off + chunk_size]
            payload = (load_addr + off).to_bytes(4, "big") + piece
            send_frame_checked(SFL_CMD_LOAD, payload)

        # Jump to `load_addr`.
        send_frame_checked(SFL_CMD_JUMP, load_addr.to_bytes(4, "big"))
    finally:
        ser.timeout = old_timeout

    return time.monotonic() - t0


def capture_hw_test_output(ser: serial.Serial, timeout: float = 30.0) -> str:
    buf      = ""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        chunk = ser.read(ser.in_waiting or 1)
        if chunk:
            text = chunk.decode("utf-8", errors="replace")
            sys.stdout.write(text)
            sys.stdout.flush()
            buf += text
            if "[LITEXNN_HW_TEST_DONE]" in buf:
                return strip_ansi(buf)
    raise TimeoutError(
        f"Timed out waiting for [LITEXNN_HW_TEST_DONE]. Captured:\n{strip_ansi(buf)[-1000:]}"
    )


def parse_hw_telemetry(log_text: str, sys_clk_freq: int, models_meta: dict) -> dict:
    caps_match = re.search(r"\[HW_CAPS\]\s*(\{.*\})", log_text)
    hw_caps    = json.loads(caps_match.group(1)) if caps_match else {}

    model_runs = {}
    for m in re.finditer(r"\[MODEL_RESULT\]\s*(\{.*\})", log_text):
        entry = json.loads(m.group(1))
        name  = entry["model"]
        base_arch = "mlp" if "mlp" in name else "cnn"
        meta  = models_meta.get(base_arch, {})

        samples     = max(1, int(entry["samples"]))
        cpu_cyc_inf = entry["total_cpu_cycles"] / samples
        hw_cyc_inf  = entry["total_hw_cycles"] / samples
        st_cyc_inf  = entry["total_hw_stall_cycles"] / samples
        stall_pct   = (100.0 * st_cyc_inf / hw_cyc_inf) if hw_cyc_inf > 0 else 0.0
        lat_ms      = (cpu_cyc_inf * 1e3) / float(sys_clk_freq)
        hw_lat_ms   = (hw_cyc_inf * 1e3) / float(sys_clk_freq)

        padded_ops  = meta.get("padded_ops_per_inf", 0)
        logical_ops = meta.get("logical_ops_per_inf", 0)
        hw_padded_gops  = (padded_ops * float(sys_clk_freq)) / (hw_cyc_inf * 1e9) if hw_cyc_inf > 0 else 0.0
        hw_logical_gops = (logical_ops * float(sys_clk_freq)) / (hw_cyc_inf * 1e9) if hw_cyc_inf > 0 else 0.0
        e2e_logical_gops = (logical_ops * float(sys_clk_freq)) / (cpu_cyc_inf * 1e9) if cpu_cyc_inf > 0 else 0.0

        entry.update({
            "cpu_cycles_per_inf":      round(cpu_cyc_inf, 1),
            "hw_cycles_per_inf":       round(hw_cyc_inf, 1),
            "hw_stall_cycles_per_inf": round(st_cyc_inf, 1),
            "hw_stall_pct":            round(stall_pct, 2),
            "e2e_latency_ms":          round(lat_ms, 4),
            "hw_tile_time_ms":         round(hw_lat_ms, 4),
            "hw_padded_gops":          round(hw_padded_gops, 4),
            "hw_logical_gops":         round(hw_logical_gops, 4),
            "e2e_logical_gops":        round(e2e_logical_gops, 4),
            "logical_ops_per_inf":     logical_ops,
            "padded_ops_per_inf":      padded_ops,
        })
        model_runs[name] = entry

    passed = "[LITEXNN_HW_PASS]" in log_text and "[LITEXNN_HW_FAIL]" not in log_text
    return {
        "passed":       passed,
        "sys_clk_hz":   sys_clk_freq,
        "hw_caps":      hw_caps,
        "models_meta":  models_meta,
        "model_runs":   model_runs,
    }


def load_sram_bitstream(build_dir: Path) -> None:
    gateware_dir = build_dir / "gateware"
    bits = sorted(gateware_dir.glob("*.bit"))
    if not bits:
        raise FileNotFoundError(f"No SRAM .bit file found in {gateware_dir}")
    bit_path = bits[0]
    print(f"[LOAD] Programming FPGA volatile SRAM via openFPGALoader (6 MHz): {bit_path}")
    subprocess.run(
        ["/usr/bin/openFPGALoader", "-c", "digilent_hs2", str(bit_path)],
        check=True,
    )


# CLI Entry Point ----------------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="LiteXNN Unit U7: Build bare-metal firmware & verify on XC7K70T.")
    p.add_argument("--build-dir",     default="/tmp/opencode/litexnn/soc_xc7k70t", type=Path, help="LiteX SoC build directory.")
    p.add_argument("--work-dir",      default="/tmp/opencode/litexnn/hw_test_work", type=Path, help="Scratch directory for models & firmware.")
    p.add_argument("--port",          default="/dev/ttyUSB0", help="Serial UART device connected to LiteX BIOS.")
    p.add_argument("--baud",          default=115200, type=int, help="Serial UART baudrate.")
    p.add_argument("--load",          action="store_true", help="Load bitstream into volatile FPGA SRAM before running.")
    p.add_argument("--build-fw-only", action="store_true", help="Compile ONNX models and bare-metal firmware without opening UART.")
    p.add_argument("--tile-m",        default=16, type=int, help="Tile M dimension.")
    p.add_argument("--tile-n",        default=16, type=int, help="Tile N dimension.")
    p.add_argument("--tile-k",        default=16, type=int, help="Tile K dimension.")
    p.add_argument("--simd-k",        default=8, type=int, help="PE SIMD_K width.")
    p.add_argument("--lanes-n",       default=8, type=int, help="PE LANES_N count.")
    p.add_argument("--dma-bus-width", default=128, type=int, help="TensorDMA bus width in bits.")
    p.add_argument("--samples",       default=16, type=int, help="Number of golden MNIST samples per model.")
    p.add_argument("--n-train",       default=1200, type=int, help="Offline training samples for U0 model export.")
    p.add_argument("--epochs",        default=6, type=int, help="Offline training epochs for U0 model export.")
    p.add_argument("--out-json",      default=None, type=Path, help="Optional output path for JSON verification report.")
    args = p.parse_args()

    csrs, constants = parse_csr_csv(args.build_dir / "csr.csv")
    sys_clk_freq    = int(constants.get("config_clock_frequency", 100_000_000))

    hw_cfg = HardwareConfig(
        tile_m        = args.tile_m,
        tile_n        = args.tile_n,
        tile_k        = args.tile_k,
        simd_k        = args.simd_k,
        lanes_n       = args.lanes_n,
        dma_bus_width = args.dma_bus_width,
    )

    print(f"[1/4] Training & compiling MNIST MLP + CNN INT8 QDQ packages and building RV32 firmware in {args.work_dir}...")
    fw_info = prepare_and_build_hw_firmware(
        build_dir   = args.build_dir,
        work_dir    = args.work_dir,
        hw_cfg      = hw_cfg,
        num_samples = args.samples,
        n_train     = args.n_train,
        epochs      = args.epochs,
    )
    print(f"      Built {fw_info['bin_path']} ({fw_info['bin_bytes']} bytes).")

    if args.build_fw_only:
        return

    ser = serial.Serial(args.port, args.baud, timeout=0.05, write_timeout=2.0)
    try:
        if args.load:
            ser.reset_input_buffer()
            load_sram_bitstream(args.build_dir)

        print(f"[2/4] Synchronizing with LiteX BIOS on {args.port} ({args.baud} baud)...")
        boot_banner = sync_bios_prompt(ser, timeout=25.0)
        if "Memtest OK" in boot_banner:
            print("      BIOS SDRAM init & Memtest OK detected.")

        fw_bytes = Path(fw_info["bin_path"]).read_bytes()
        print(f"[3/4] Uploading {len(fw_bytes)} bytes to 0x40000000 via BIOS serialboot (SFL)...")
        up_sec = upload_and_boot_sfl(ser, fw_bytes, load_addr=0x40000000)
        print(f"      Upload & jump complete in {up_sec:.2f}s ({len(fw_bytes) / (up_sec * 1024.0):.1f} KiB/s).")

        print("[4/4] Capturing live XC7K70T VexRiscv + LiteXNNCore execution output...")
        raw_log = capture_hw_test_output(ser, timeout=30.0)
    finally:
        ser.close()

    report = parse_hw_telemetry(raw_log, sys_clk_freq=sys_clk_freq, models_meta=fw_info["models_meta"])
    report["firmware_bytes"] = fw_info["bin_bytes"]
    report["upload_seconds"] = round(up_sec, 3)

    out_json = args.out_json or (args.work_dir / "hw_test_results.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved hardware verification report to {out_json}")

    if not report["passed"]:
        raise SystemExit("LiteXNN on-board hardware verification FAILED!")


if __name__ == "__main__":
    main()
