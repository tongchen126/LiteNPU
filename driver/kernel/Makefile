#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
# Out-of-tree Kbuild Makefile for `litenpu_npu.ko` (NPU character-device driver).
# Stages all kernel + freestanding shared `driver/common/` sources into
# `$(OUT_DIR)/_stage` so zero Kbuild artifacts are left in `driver/kernel/`
# or `driver/common/`. Supports `KDIR`, `ARCH`, `CROSS_COMPILE`, `KERNEL_CC`,
# `KERNEL_LD`, and `OUT_DIR`.
#

HERE      := $(patsubst %/,%,$(dir $(abspath $(lastword $(MAKEFILE_LIST)))))
REPO_ROOT := $(abspath $(HERE)/../..)

include $(HERE)/../sources.mk

COMMON_KBUILD_OBJS := $(patsubst $(LITENPU_DRIVER_DIR)/common/%.c,common/%.o,$(LITENPU_DRIVER_KERNEL_SHARED_SRCS))

LITENPU_BUILD_DIR ?= build
ifeq ($(filter /%,$(LITENPU_BUILD_DIR)),)
  OUT_DIR ?= $(REPO_ROOT)/$(LITENPU_BUILD_DIR)/kernel_npu
else
  OUT_DIR ?= $(LITENPU_BUILD_DIR)/kernel_npu
endif

# Resolve relative OUT_DIR against REPO_ROOT so Kbuild `M=$(STAGE_DIR)` always gets an absolute path.
ifeq ($(filter /%,$(OUT_DIR)),)
  override OUT_DIR := $(abspath $(REPO_ROOT)/$(OUT_DIR))
else
  override OUT_DIR := $(abspath $(OUT_DIR))
endif

STAGE_DIR := $(OUT_DIR)/_stage
KDIR      ?= /lib/modules/$(shell uname -r)/build

KBUILD_ARGS := -C $(KDIR) M=$(STAGE_DIR)
ifneq ($(strip $(ARCH)),)
  KBUILD_ARGS += ARCH=$(ARCH)
endif
ifneq ($(strip $(CROSS_COMPILE)),)
  KBUILD_ARGS += CROSS_COMPILE=$(CROSS_COMPILE)
endif
ifneq ($(strip $(KERNEL_CC)),)
  KBUILD_ARGS += CC="$(KERNEL_CC)"
endif
ifneq ($(strip $(KERNEL_LD)),)
  KBUILD_ARGS += LD="$(KERNEL_LD)"
endif

CORE_SRCS    := $(sort $(wildcard $(HERE)/core/*.c $(HERE)/core/*.h))
BUS_SRCS     := $(sort $(wildcard $(HERE)/bus/*.c))
HAS_PCI_BUS  := $(if $(wildcard $(HERE)/bus/npu_pci.c),1,0)
UAPI_SRCS    := $(sort $(wildcard $(HERE)/include/uapi/*.h))
DRV_INC_SRCS := $(LITENPU_DRIVER_KERNEL_SHARED_INTERNAL_HDRS)
COMMON_SRCS  := $(LITENPU_DRIVER_KERNEL_SHARED_HDRS) $(LITENPU_DRIVER_KERNEL_SHARED_SRCS)

ALL_INPUTS := $(CORE_SRCS) $(BUS_SRCS) $(UAPI_SRCS) $(DRV_INC_SRCS) $(COMMON_SRCS) $(HERE)/Makefile $(REPO_ROOT)/driver/sources.mk

.PHONY: all stage modules clean

all: modules

stage: $(STAGE_DIR)/.staged

$(STAGE_DIR)/.staged: $(ALL_INPUTS)
	@mkdir -p \
		$(STAGE_DIR)/include/uapi \
		$(STAGE_DIR)/core \
		$(STAGE_DIR)/bus \
		$(STAGE_DIR)/drv_include \
		$(STAGE_DIR)/common
	@cp -f $(HERE)/include/uapi/*.h $(STAGE_DIR)/include/uapi/
	@cp -f $(HERE)/core/*.h $(HERE)/core/*.c $(STAGE_DIR)/core/
	@if [ -n "$(strip $(BUS_SRCS))" ]; then cp -f $(BUS_SRCS) $(STAGE_DIR)/bus/; fi
	@cp -f $(DRV_INC_SRCS) $(STAGE_DIR)/drv_include/
	@cp -f $(LITENPU_DRIVER_KERNEL_SHARED_HDRS) $(STAGE_DIR)/common/
	@cp -f $(LITENPU_DRIVER_KERNEL_SHARED_SRCS) $(STAGE_DIR)/common/
	@{ \
		printf '%s\n' 'obj-m += litenpu_npu.o'; \
		printf '%s\n' 'litenpu_npu-y := \'; \
		printf '%s\n' '	core/npu_main.o \'; \
		printf '%s\n' '	core/npu_mem.o \'; \
		printf '%s\n' '	core/npu_graph.o \'; \
		printf '%s\n' '	core/npu_queue.o \'; \
		printf '%s\n' '	core/npu_telemetry.o \'; \
		printf '%s\n' '	core/npu_ops.o \'; \
		printf '%s\n' '	$(COMMON_KBUILD_OBJS)'; \
		printf '%s\n' 'litenpu_npu-$$(CONFIG_OF) += bus/npu_platform.o'; \
		if [ "$(HAS_PCI_BUS)" = "1" ]; then \
			printf '%s\n' 'litenpu_npu-$$(CONFIG_PCI) += bus/npu_pci.o'; \
		fi; \
		printf '%s\n' ''; \
		printf '%s\n' 'ccflags-y := -DLITENPU_FREESTANDING=1 -D__KERNEL__ \'; \
		if [ "$(HAS_PCI_BUS)" = "1" ]; then \
			printf '%s\n' '	-DLITENPU_ENABLE_PCI_BUS=1 \'; \
		fi; \
		printf '%s\n' '	-DLITENPU_DEFAULT_MAX_DEVICES=1 \'; \
		printf '%s\n' '	-DLITENPU_DEFAULT_BO_SLOTS=4 \'; \
		printf '%s\n' '	-DLITENPU_DEFAULT_JOB_SLOTS=4 \'; \
		printf '%s\n' '	-DLITENPU_DEFERRED_QUEUE_CAP=1 \'; \
		printf '%s\n' '	-DLITENPU_DEFERRED_DESC_CAP=0 \'; \
		printf '%s\n' '	-I$$(src)/include \'; \
		printf '%s\n' '	-I$$(src)/core \'; \
		printf '%s\n' '	-I$$(src)/drv_include \'; \
		printf '%s\n' '	-I$$(src)/common \'; \
		printf '%s\n' '	-Wall -Wextra -Wno-unused-parameter'; \
	} > $(STAGE_DIR)/Kbuild
	@touch $@

modules: stage
	$(MAKE) $(KBUILD_ARGS) modules
	@cp -f $(STAGE_DIR)/litenpu_npu.ko $(OUT_DIR)/litenpu_npu.ko

clean:
	@if [ -d "$(KDIR)" ] && [ -d "$(STAGE_DIR)" ]; then \
		$(MAKE) $(KBUILD_ARGS) clean || true; \
	fi
	$(RM) -rf $(STAGE_DIR) $(OUT_DIR)/litenpu_npu.ko
