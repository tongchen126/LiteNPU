#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
# Standalone out-of-tree Kbuild Makefile for `npu_test_dmabuf.ko`.
# Stages sources into `$(OUT_DIR)/_stage` so zero Kbuild artifacts are left
# in `test/c_fixtures/kernel_dmabuf_exporter/`. Supports `KDIR`, `ARCH`,
# `CROSS_COMPILE`, `KERNEL_CC`, `KERNEL_LD`, `LITENPU_BUILD_DIR`, and `OUT_DIR`.
#

HERE      := $(patsubst %/,%,$(dir $(abspath $(lastword $(MAKEFILE_LIST)))))
REPO_ROOT := $(abspath $(HERE)/../../..)

LITENPU_BUILD_DIR ?= build
ifeq ($(filter /%,$(LITENPU_BUILD_DIR)),)
  OUT_DIR ?= $(REPO_ROOT)/$(LITENPU_BUILD_DIR)/stage2b_builds/npu_test_dmabuf
else
  OUT_DIR ?= $(LITENPU_BUILD_DIR)/stage2b_builds/npu_test_dmabuf
endif

ifeq ($(filter /%,$(OUT_DIR)),)
  override OUT_DIR := $(abspath $(REPO_ROOT)/$(OUT_DIR))
else
  override OUT_DIR := $(abspath $(OUT_DIR))
endif

STAGE_DIR := $(OUT_DIR)/_stage
KREL      ?= $(shell uname -r)
KMOD_BASE ?= $(addprefix /,lib)
KDIR      ?= $(KMOD_BASE)/modules/$(KREL)/build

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

ALL_INPUTS := $(HERE)/npu_test_dmabuf.c $(HERE)/Makefile

.PHONY: all stage modules clean

all: modules

stage: $(STAGE_DIR)/.staged

$(STAGE_DIR)/.staged: $(ALL_INPUTS)
	@mkdir -p $(STAGE_DIR)
	@cp -f $(HERE)/npu_test_dmabuf.c $(STAGE_DIR)/
	@{ \
		printf '%s\n' 'obj-m += npu_test_dmabuf.o'; \
		printf '%s\n' 'ccflags-y := -Wall -Wextra -Wno-unused-parameter'; \
	} > $(STAGE_DIR)/Kbuild
	@touch $@

modules: stage
	$(MAKE) $(KBUILD_ARGS) modules
	@cp -f $(STAGE_DIR)/npu_test_dmabuf.ko $(OUT_DIR)/npu_test_dmabuf.ko

clean:
	@if [ -d "$(KDIR)" ] && [ -d "$(STAGE_DIR)" ]; then \
		$(MAKE) $(KBUILD_ARGS) clean || true; \
	fi
	$(RM) -rf $(STAGE_DIR) $(OUT_DIR)/npu_test_dmabuf.ko
