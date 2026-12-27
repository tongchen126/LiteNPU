#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
# Build the PCIe Linux user-space & kernel driver stack (`liblitenpu.so`,
# `liblitenpu.a`, `litenpu_diag`, `demo_pcie_linux`, `post_linux`, and optional
# `litenpu_npu.ko`) by reusing `demo/riscv_linux/` sources directly with zero
# source duplication.
#

HERE      := $(patsubst %/,%,$(dir $(abspath $(lastword $(MAKEFILE_LIST)))))
REPO_ROOT := $(abspath $(HERE)/../..)

ifeq ($(origin CC),default)
  CC := gcc
endif
ifeq ($(origin AR),default)
  AR := ar
endif

LITENPU_BUILD_DIR ?= build
ifeq ($(filter /%,$(LITENPU_BUILD_DIR)),)
  OUT_DIR ?= $(REPO_ROOT)/$(LITENPU_BUILD_DIR)/demo_pcie_linux
else
  OUT_DIR ?= $(LITENPU_BUILD_DIR)/demo_pcie_linux
endif
# Resolve relative OUT_DIR against REPO_ROOT so `make -C demo/pcie_linux OUT_DIR=build/...`
# (and out-of-tree kmod staging) uses the repository build directory, not demo/pcie_linux/.
ifneq ($(filter /%,$(OUT_DIR)),)
  override OUT_DIR := $(abspath $(OUT_DIR))
else
  override OUT_DIR := $(abspath $(REPO_ROOT)/$(OUT_DIR))
endif

KDIR      ?= /lib/modules/$(shell uname -r)/build
SKIP_KMOD ?= 0
LITENPU_ENABLE_MOCK_BACKEND ?= 0
DRIVER_BACKEND_MODE := $(if $(filter 1,$(LITENPU_ENABLE_MOCK_BACKEND)),mock,prod)
DRIVER_MODE_STAMP   := $(OUT_DIR)/.driver_mode

CFLAGS  := -std=c11 -D_DEFAULT_SOURCE -D_POSIX_C_SOURCE=200809L -D_FILE_OFFSET_BITS=64 \
           -O2 -Wall -Wextra -Werror -I$(REPO_ROOT)/driver/include $(EXTRA_CFLAGS)
LDFLAGS := -L$(OUT_DIR) -Wl,-rpath,'$$ORIGIN' -llitenpu -pthread -lm $(EXTRA_LDFLAGS)

LIB_SHARED := $(OUT_DIR)/liblitenpu.so
LIB_STATIC := $(OUT_DIR)/liblitenpu.a
DIAG_BIN   := $(OUT_DIR)/litenpu_diag

DEMO_SRC   := $(REPO_ROOT)/demo/app_common/demo_linux/demo_linux_main.c
POST_SRC   := $(REPO_ROOT)/demo/app_common/post_linux/post_linux_main.c
MONITOR_SRC := $(REPO_ROOT)/demo/app_common/monitor/litenpu_monitor_main.c
APP_DEMO   := $(OUT_DIR)/demo_pcie_linux
APP_POST   := $(OUT_DIR)/post_linux
APP_MONITOR := $(OUT_DIR)/litenpu_monitor
KMOD_OUT   := $(OUT_DIR)/litenpu_npu.ko

DRIVER_INPUTS := $(sort $(wildcard \
	$(REPO_ROOT)/driver/Makefile \
	$(REPO_ROOT)/driver/sources.mk \
	$(REPO_ROOT)/driver/liblitenpu.map \
	$(REPO_ROOT)/driver/include/*.h \
	$(REPO_ROOT)/driver/include/internal/*.h \
	$(REPO_ROOT)/driver/kernel/include/uapi/*.h \
	$(REPO_ROOT)/driver/common/* \
	$(REPO_ROOT)/driver/backends/* \
	$(REPO_ROOT)/driver/tools/*))

KMOD_ARGS := KDIR=$(KDIR) OUT_DIR=$(OUT_DIR)/kernel_npu
ifneq ($(strip $(ARCH)),)
  KMOD_ARGS += ARCH=$(ARCH)
endif
ifneq ($(strip $(CROSS_COMPILE)),)
  KMOD_ARGS += CROSS_COMPILE=$(CROSS_COMPILE)
endif
ifneq ($(strip $(KERNEL_CC)),)
  KMOD_ARGS += KERNEL_CC="$(KERNEL_CC)"
endif
ifneq ($(strip $(KERNEL_LD)),)
  KMOD_ARGS += KERNEL_LD="$(KERNEL_LD)"
endif

.PHONY: all driver apps kmod kmod_if_avail clean FORCE

all: driver apps kmod_if_avail

$(OUT_DIR):
	@mkdir -p $@

FORCE:

$(DRIVER_MODE_STAMP): FORCE | $(OUT_DIR)
	@if [ ! -f "$@" ] || [ "$$(cat "$@")" != "$(DRIVER_BACKEND_MODE)" ]; then \
		printf '%s\n' "$(DRIVER_BACKEND_MODE)" > "$@"; \
	fi

driver: $(LIB_SHARED) $(LIB_STATIC) $(DIAG_BIN)

$(LIB_SHARED): $(DRIVER_INPUTS) $(DRIVER_MODE_STAMP) | $(OUT_DIR)
	$(MAKE) -C $(REPO_ROOT)/driver OUT_DIR=$(OUT_DIR) CC=$(CC) AR=$(AR) LITENPU_ENABLE_MOCK_BACKEND=$(LITENPU_ENABLE_MOCK_BACKEND) all

$(LIB_STATIC) $(DIAG_BIN): $(LIB_SHARED)
	@test -f $@ || $(MAKE) -C $(REPO_ROOT)/driver OUT_DIR=$(OUT_DIR) CC=$(CC) AR=$(AR) LITENPU_ENABLE_MOCK_BACKEND=$(LITENPU_ENABLE_MOCK_BACKEND) all

apps: $(APP_DEMO) $(APP_POST) $(APP_MONITOR)

$(APP_DEMO): $(DEMO_SRC) $(LIB_SHARED) | $(OUT_DIR)
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

$(APP_POST): $(POST_SRC) $(LIB_SHARED) | $(OUT_DIR)
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

$(APP_MONITOR): $(MONITOR_SRC) $(LIB_SHARED) | $(OUT_DIR)
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

kmod: | $(OUT_DIR)
	@if [ ! -d "$(KDIR)" ]; then \
		echo "Error: kernel build directory KDIR='$(KDIR)' does not exist." >&2; \
		echo "Install linux-headers-$$(uname -r), pass KDIR=<path>, or set SKIP_KMOD=1." >&2; \
		exit 1; \
	fi
	@mkdir -p $(OUT_DIR)/kernel_npu
	$(MAKE) -C $(REPO_ROOT)/driver/kernel $(KMOD_ARGS) modules
	@cp -f $(OUT_DIR)/kernel_npu/litenpu_npu.ko $(KMOD_OUT)

kmod_if_avail:
ifeq ($(SKIP_KMOD),1)
	@echo "[pcie_linux] SKIP_KMOD=1; skipping kernel module build."
else
	@if [ -d "$(KDIR)" ]; then \
		$(MAKE) -C $(HERE) OUT_DIR=$(OUT_DIR) KDIR=$(KDIR) kmod; \
	else \
		echo "[pcie_linux] Notice: KDIR='$(KDIR)' not found; skipping litenpu_npu.ko (install linux-headers-$$(uname -r) or pass KDIR=...)."; \
	fi
endif

clean:
	$(RM) -f $(APP_DEMO) $(APP_POST) $(APP_MONITOR) $(KMOD_OUT) $(DRIVER_MODE_STAMP)
	$(MAKE) -C $(REPO_ROOT)/driver OUT_DIR=$(OUT_DIR) clean
	@if [ -d "$(OUT_DIR)/kernel_npu" ]; then \
		$(MAKE) -C $(REPO_ROOT)/driver/kernel $(KMOD_ARGS) clean || true; \
		$(RM) -rf $(OUT_DIR)/kernel_npu; \
	fi
