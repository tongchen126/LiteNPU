#
# This file is part of LiteXNN.
#
# Copyright (c) 2026 LiteXNN Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
# Out-of-tree Makefile for the standalone persistent LiteXNN scheduler firmware.
#

FW_DIR      := $(patsubst %/,%,$(dir $(abspath $(lastword $(MAKEFILE_LIST)))))
OUT_DIR     ?= .
LITEXNN_INC ?= $(abspath $(FW_DIR)/../../../software/include)
LITEXNN_SRC ?= $(abspath $(FW_DIR)/../../../software/src)
SCHED_DEBUG ?= LITEXNN_SCHED_DEBUG_INFO

ifeq ($(strip $(BUILD_DIR)),)
$(error BUILD_DIR must point to a LiteX SoC build directory containing software/include/generated/variables.mak)
endif

include $(BUILD_DIR)/software/include/generated/variables.mak
include $(SOC_DIRECTORY)/software/common.mak

ifeq ($(findstring LITEXNN_SCHED_DEBUG,$(EXTRA_CFLAGS)),)
SCHED_DEBUG_CFLAG := -DLITEXNN_SCHED_DEBUG=$(SCHED_DEBUG)
else
SCHED_DEBUG_CFLAG :=
endif

INCLUDES := $(patsubst -I%,-isystem %,$(INCLUDES))
CFLAGS += -std=gnu11 -I$(LITEXNN_INC) -I$(LITEXNN_SRC) -I$(FW_DIR) -O2 -Wall -Wextra -Werror $(SCHED_DEBUG_CFLAG) $(EXTRA_CFLAGS)

OBJ_NAMES = \
	crt0.o \
	litexnn_runtime.o \
	litexnn_ops_cpu.o \
	litexnn_loader.o \
	litexnn_scheduler.o \
	litexnn_hw_dispatch.o \
	litexnn_hal_litex.o \
	main.o

OBJECTS = $(addprefix $(OUT_DIR)/,$(OBJ_NAMES))

COMMA = ,
REGULAR_LIBS = $(filter-out $(ALWAYS_LINK_LIBS),$(LIBS))
ALWAYS_LINK_LIBFLAGS = $(if $(ALWAYS_LINK_LIBS),-Wl$(COMMA)--whole-archive $(ALWAYS_LINK_LIBS:lib%=-l%) -Wl$(COMMA)--no-whole-archive)

TARGET_ELF = $(OUT_DIR)/litexnn_scheduler_fw.elf
TARGET_BIN = $(OUT_DIR)/litexnn_scheduler_fw.bin

all: $(TARGET_BIN)

$(OUT_DIR):
	@mkdir -p $(OUT_DIR)

$(OUT_DIR)/%.bin: $(OUT_DIR)/%.elf
	$(OBJCOPY) -O binary $< $@
	chmod -x $@

$(TARGET_ELF): $(OBJECTS) $(FW_DIR)/linker.ld
	$(CC) $(LDFLAGS) -T $(FW_DIR)/linker.ld -N -o $@ \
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

VPATH = $(FW_DIR):$(LITEXNN_SRC):$(BIOS_DIRECTORY):$(CPU_DIRECTORY)

$(OUT_DIR)/%.o: %.c | $(OUT_DIR)
	$(compile)

$(OUT_DIR)/%.o: %.S | $(OUT_DIR)
	$(assemble)

clean:
	$(RM) $(OBJECTS) $(OBJECTS:.o=.d) $(TARGET_ELF) $(TARGET_BIN) $(TARGET_ELF).map

.PHONY: all clean
