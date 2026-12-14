#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
# Freestanding RISC-V Onboard DDR Calibration & CommandRing v2 0-ULP Self-Test Boot ROM
# for `targets/xc7k70t_litenpu_pcie.py` and `targets/rk_xcku5p_litenpu_pcie.py`.
#

ROM_DIR     := $(patsubst %/,%,$(dir $(abspath $(lastword $(MAKEFILE_LIST)))))
OUT_DIR     ?= .
LITENPU_INC ?= $(abspath $(ROM_DIR)/../include)

ifeq ($(strip $(BUILD_DIR)),)
$(error BUILD_DIR must point to a LiteX SoC build directory containing software/include/generated/variables.mak)
endif

include $(BUILD_DIR)/software/include/generated/variables.mak
include $(SOC_DIRECTORY)/software/common.mak

INCLUDES := $(patsubst -I%,-isystem %,$(INCLUDES))
CFLAGS += -std=gnu11 -I$(LITENPU_INC) -I$(ROM_DIR) -Os -Wall -Wextra -Werror $(EXTRA_CFLAGS)

OBJ_NAMES = \
	crt0.o \
	main.o

OBJECTS = $(addprefix $(OUT_DIR)/,$(OBJ_NAMES))

COMMA = ,
REGULAR_LIBS = $(filter-out $(ALWAYS_LINK_LIBS),$(LIBS))
ALWAYS_LINK_LIBFLAGS = $(if $(ALWAYS_LINK_LIBS),-Wl$(COMMA)--whole-archive $(ALWAYS_LINK_LIBS:lib%=-l%) -Wl$(COMMA)--no-whole-archive)

LSCRIPT    = $(BIOS_DIRECTORY)/linker.ld
TARGET_ELF = $(OUT_DIR)/pcie_boot_rom.elf
TARGET_BIN = $(OUT_DIR)/pcie_boot_rom.bin

all: $(TARGET_BIN)
	$(PYTHON) -m litex.soc.software.memusage $(TARGET_ELF) $(BUILD_DIR)/software/include/generated/regions.ld $(TRIPLE)

$(OUT_DIR):
	@mkdir -p $(OUT_DIR)

$(OUT_DIR)/%.bin: $(OUT_DIR)/%.elf
	$(OBJCOPY) -O binary $< $@
	chmod -x $@

$(TARGET_ELF): $(OBJECTS) $(LSCRIPT)
	$(CC) $(LDFLAGS) -T $(LSCRIPT) -N -o $@ \
		$(OBJECTS) \
		$(PACKAGES:%=-L$(BUILD_DIR)/software/%) \
		-Wl,--start-group \
		$(REGULAR_LIBS:lib%=-l%) \
		$(ALWAYS_LINK_LIBFLAGS) \
		-Wl,--end-group \
		-Wl,--gc-sections \
		-Wl,-Map,$@.map
	chmod -x $@

-include $(OBJECTS:.o=.d)

VPATH = $(ROM_DIR):$(BIOS_DIRECTORY):$(CPU_DIRECTORY)

$(OUT_DIR)/%.o: %.c | $(OUT_DIR)
	$(compile)

$(OUT_DIR)/%.o: %.S | $(OUT_DIR)
	$(assemble)

clean:
	$(RM) $(OBJECTS) $(OBJECTS:.o=.d) $(TARGET_ELF) $(TARGET_BIN) $(TARGET_ELF).map

.PHONY: all clean
