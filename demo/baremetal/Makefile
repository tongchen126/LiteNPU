#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
# Out-of-tree LiteX bare-metal Makefile for `demo_baremetal.elf` / `demo_baremetal.bin`.
#

HERE      := $(patsubst %/,%,$(dir $(abspath $(lastword $(MAKEFILE_LIST)))))
REPO_ROOT := $(abspath $(HERE)/../..)

include $(REPO_ROOT)/driver/sources.mk

LITENPU_BUILD_DIR ?= build
ifeq ($(filter /%,$(LITENPU_BUILD_DIR)),)
  BUILD_DIR ?= $(REPO_ROOT)/$(LITENPU_BUILD_DIR)
else
  BUILD_DIR ?= $(LITENPU_BUILD_DIR)
endif
OUT_DIR      ?= $(BUILD_DIR)
OBJ_DIR      := $(OUT_DIR)/obj_baremetal
EXTRA_CFLAGS ?=

include $(BUILD_DIR)/software/include/generated/variables.mak
include $(SOC_DIRECTORY)/software/common.mak

# Override BUILDINC_DIRECTORY in case variables.mak came from a relocated/reused SoC dir.
override BUILDINC_DIRECTORY := $(BUILD_DIR)/software/include

DEMO_INCLUDES := \
	-I$(OUT_DIR) \
	-I$(REPO_ROOT)/driver/include \
	-I$(REPO_ROOT)/driver/include/internal \
	-I$(REPO_ROOT)/driver/common \
	-I$(REPO_ROOT)/demo/app_common

ifeq ($(findstring LITENPU_PROFILE_BAREMETAL,$(EXTRA_CFLAGS)),)
  PROFILE_CFLAGS := -DLITENPU_PROFILE_BAREMETAL=1
else
  PROFILE_CFLAGS :=
endif

PYTHON_BIN ?= python3
DEMO_PKGS_HDR := $(OUT_DIR)/generated_demo_pkgs.h
DEMO_PKGS_GEN := $(REPO_ROOT)/demo/app_common/gen_demo_models.py
CSR_CSV_FOR_DEMO := $(firstword $(wildcard \
	$(OUT_DIR)/csr.csv \
	$(BUILD_DIR)/csr.csv \
	$(BUILD_DIR)/soc/csr.csv \
	$(OUT_DIR)/soc/csr.csv))
ifeq ($(strip $(CSR_CSV_FOR_DEMO)),)
  CSR_CSV_FOR_DEMO := $(OUT_DIR)/csr.csv
endif

DEMO_CFLAGS := \
	$(filter-out -Os -O0 -O1 -O3,$(CFLAGS)) \
	-std=gnu99 -O2 -Wall -Wextra -Werror \
	-ffunction-sections -fdata-sections \
	$(PROFILE_CFLAGS) \
	$(DEMO_INCLUDES) \
	$(EXTRA_CFLAGS)

DRV_COMMON_SRCS := $(LITENPU_DRIVER_COMMON_SRCS)
BACKEND_SRC     := $(LITENPU_DRIVER_BACKEND_BAREMETAL_SRCS)
SUITE_SRC   := $(REPO_ROOT)/demo/app_common/litenpu_demo_suite.c
MAIN_SRC    := $(HERE)/main.c

OBJECTS := \
	$(OBJ_DIR)/crt0.o \
	$(patsubst %.c,$(OBJ_DIR)/drv_%.o,$(notdir $(DRV_COMMON_SRCS))) \
	$(OBJ_DIR)/backend_baremetal.o \
	$(OBJ_DIR)/litenpu_demo_suite.o \
	$(OBJ_DIR)/main.o

COMMA                := ,
REGULAR_LIBS         := $(filter-out $(ALWAYS_LINK_LIBS),$(LIBS))
ALWAYS_LINK_LIBFLAGS := $(if $(ALWAYS_LINK_LIBS),-Wl$(COMMA)--whole-archive $(ALWAYS_LINK_LIBS:lib%=-l%) -Wl$(COMMA)--no-whole-archive)

ELF_TARGET := $(OUT_DIR)/demo_baremetal.elf
BIN_TARGET := $(OUT_DIR)/demo_baremetal.bin

all: $(BIN_TARGET)

$(OBJ_DIR):
	@mkdir -p $(OBJ_DIR) $(OUT_DIR)

$(OBJ_DIR)/crt0.o: $(CPU_DIRECTORY)/crt0.S | $(OBJ_DIR)
	$(CC) -c $(CFLAGS) -I$(BUILDINC_DIRECTORY) -o $@ $<

$(OBJ_DIR)/drv_%.o: $(REPO_ROOT)/driver/common/%.c | $(OBJ_DIR)
	$(CC) -c $(DEMO_CFLAGS) -I$(BUILDINC_DIRECTORY) -o $@ $<

$(OBJ_DIR)/backend_baremetal.o: $(BACKEND_SRC) | $(OBJ_DIR)
	$(CC) -c $(DEMO_CFLAGS) -I$(BUILDINC_DIRECTORY) -o $@ $<

$(DEMO_PKGS_HDR): $(DEMO_PKGS_GEN) $(CSR_CSV_FOR_DEMO) | $(OBJ_DIR)
	$(PYTHON_BIN) $(DEMO_PKGS_GEN) --csr-csv $(CSR_CSV_FOR_DEMO) --out-header $@

$(OBJ_DIR)/litenpu_demo_suite.o: $(SUITE_SRC) $(DEMO_PKGS_HDR) | $(OBJ_DIR)
	$(CC) -c $(DEMO_CFLAGS) -I$(BUILDINC_DIRECTORY) -o $@ $<

$(OBJ_DIR)/main.o: $(MAIN_SRC) | $(OBJ_DIR)
	$(CC) -c $(DEMO_CFLAGS) -I$(BUILDINC_DIRECTORY) -o $@ $<

$(ELF_TARGET): $(OBJECTS) $(HERE)/linker.ld
	$(CC) $(LDFLAGS) -L$(BUILDINC_DIRECTORY) -T $(HERE)/linker.ld -N -o $@ \
		$(OBJECTS) \
		$(PACKAGES:%=-L$(BUILD_DIR)/software/%) \
		-Wl,--start-group \
		$(REGULAR_LIBS:lib%=-l%) \
		$(ALWAYS_LINK_LIBFLAGS) \
		-Wl,--end-group \
		-Wl,--gc-sections \
		-Wl,-Map,$@.map
ifneq ($(OS),Windows_NT)
	chmod -x $@
endif

$(BIN_TARGET): $(ELF_TARGET)
	$(OBJCOPY) -O binary $< $@
ifneq ($(OS),Windows_NT)
	chmod -x $@
endif

-include $(OBJECTS:.o=.d)

clean:
	$(RM) -r $(OBJ_DIR) $(ELF_TARGET) $(ELF_TARGET).map $(BIN_TARGET) $(DEMO_PKGS_HDR)

.PHONY: all clean
