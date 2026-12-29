#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
# ONNX Runtime CustomOp runners (`ort_runner` C++17 + `ort_plugin_runner_c` C99)
# and plugin (`liblitenpu_ort.so`) Makefile. Uses `${CC:-gcc}`, `${CXX:-g++}`,
# `${AR:-ar}`, and `${LITENPU_BUILD_DIR:-build}` with zero hardcoded paths.
#

HERE      := $(patsubst %/,%,$(dir $(abspath $(lastword $(MAKEFILE_LIST)))))
REPO_ROOT := $(abspath $(HERE)/../..)

ifeq ($(origin CC),default)
  CC := gcc
endif
ifeq ($(origin CXX),default)
  CXX := g++
endif
ifeq ($(origin AR),default)
  AR := ar
endif

LITENPU_BUILD_DIR ?= build
ifeq ($(filter /%,$(LITENPU_BUILD_DIR)),)
  OUT_DIR ?= $(REPO_ROOT)/$(LITENPU_BUILD_DIR)/ort_adapter
else
  OUT_DIR ?= $(LITENPU_BUILD_DIR)/ort_adapter
endif

# Resolve relative OUT_DIR/DRV_DIR against REPO_ROOT (matching LITENPU_BUILD_DIR) so `make -C` stays repo-relative.
ifeq ($(filter /%,$(OUT_DIR)),)
  override OUT_DIR := $(abspath $(REPO_ROOT)/$(OUT_DIR))
else
  override OUT_DIR := $(abspath $(OUT_DIR))
endif

DRV_DIR ?= $(OUT_DIR)
ifeq ($(filter /%,$(DRV_DIR)),)
  override DRV_DIR := $(abspath $(REPO_ROOT)/$(DRV_DIR))
else
  override DRV_DIR := $(abspath $(DRV_DIR))
endif
OBJ_DIR := $(OUT_DIR)/obj

# Shared ONNX Runtime include/flag/linker detection (`driver/ort.mk`).
include $(REPO_ROOT)/driver/ort.mk

C_FLAGS   := -std=c99 -D_POSIX_C_SOURCE=200809L -D_FILE_OFFSET_BITS=64 -O2 -Wall -Wextra -Werror \
             -I$(REPO_ROOT)/driver/include -I$(HERE) -I$(REPO_ROOT)/adapters/common $(ORT_CFLAGS) $(EXTRA_CFLAGS)
EPC_CFLAGS := -std=c99 -O2 -Wall -Wextra -Werror -pedantic \
              -I$(REPO_ROOT)/driver/include -I$(HERE) $(EXTRA_CFLAGS)
CXX_FLAGS := -std=c++17 -O2 -Wall -Wextra -Werror \
             -I$(REPO_ROOT)/adapters/common $(ORT_CXXFLAGS) $(EXTRA_CXXFLAGS)

PLUGIN_SO   := $(DRV_DIR)/liblitenpu_ort.so
RUNNER_C    := $(OUT_DIR)/ort_plugin_runner_c
RUNNER_CPP  := $(OUT_DIR)/ort_runner
EPC_OBJ     := $(OBJ_DIR)/litenpu_ort_ep_context.o

.PHONY: all plugin plugin_ep runner_c runner_cpp ep_context_validator clean

all: plugin runner_c $(if $(HAS_ORT_CXX),runner_cpp)

$(OUT_DIR) $(OBJ_DIR):
	@mkdir -p $@

plugin:
	$(MAKE) -C $(REPO_ROOT)/driver OUT_DIR="$(DRV_DIR)" CC="$(CC)" AR="$(AR)" \
		ORT_INCLUDE_DIR="$(ORT_INCLUDE_DIR)" EXTRA_CFLAGS="$(EXTRA_CFLAGS)" \
		EXTRA_LDFLAGS="$(EXTRA_LDFLAGS)" all ort_plugin

plugin_ep:
	$(MAKE) -C $(REPO_ROOT)/driver OUT_DIR="$(DRV_DIR)" CC="$(CC)" AR="$(AR)" \
		ORT_INCLUDE_DIR="$(ORT_INCLUDE_DIR)" EXTRA_CFLAGS="$(EXTRA_CFLAGS)" \
		EXTRA_LDFLAGS="$(EXTRA_LDFLAGS)" all ort_plugin_ep

runner_c: $(RUNNER_C)

runner_cpp: $(RUNNER_CPP)

ep_context_validator: $(EPC_OBJ)

$(EPC_OBJ): $(HERE)/litenpu_ort_ep_context.c $(HERE)/litenpu_ort_ep_context.h $(HERE)/_ep_context_gen.h $(REPO_ROOT)/driver/include/litenpu.h $(REPO_ROOT)/driver/include/litenpu_hw_info.h | $(OBJ_DIR)
	$(CC) $(EPC_CFLAGS) -c $< -o $@

$(RUNNER_C): $(HERE)/ort_plugin_runner_c.c $(HERE)/litenpu_ort_custom_op.h $(REPO_ROOT)/driver/include/litenpu.h $(REPO_ROOT)/adapters/common/litenpu_adapter_io.h | $(OUT_DIR)
	$(CC) $(C_FLAGS) $< -o $@ -Wl,-rpath,'$$ORIGIN' -ldl -pthread -lm $(EXTRA_LDFLAGS)

$(RUNNER_CPP): $(HERE)/ort_runner.cpp | $(OUT_DIR)
	$(CXX) $(CXX_FLAGS) $< -o $@ $(ORT_LDFLAGS) -pthread $(EXTRA_LDFLAGS)

clean:
	$(RM) -rf $(OBJ_DIR) $(RUNNER_C) $(RUNNER_CPP)
