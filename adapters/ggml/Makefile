#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
# External `llama.cpp` ggml backend plugin (`libggml-litenpu.so`) Makefile.
# Uses `${CC:-gcc}`, `${CXX:-g++}`, `${LITENPU_BUILD_DIR:-build}`,
# `${LLAMA_CPP_DIR}`, `${DRIVER_DIR}`, and `${OUT_DIR}` with zero hardcoded
# absolute paths.
#

HERE      := $(patsubst %/,%,$(dir $(abspath $(lastword $(MAKEFILE_LIST)))))
REPO_ROOT := $(abspath $(HERE)/../..)

ifeq ($(origin CC),default)
  CC := gcc
endif
ifeq ($(origin CXX),default)
  CXX := g++
endif

LITENPU_BUILD_DIR ?= build
ifeq ($(filter /%,$(LITENPU_BUILD_DIR)),)
  BUILD_BASE := $(abspath $(REPO_ROOT)/$(LITENPU_BUILD_DIR))
else
  BUILD_BASE := $(abspath $(LITENPU_BUILD_DIR))
endif

OUT_DIR ?= $(BUILD_BASE)/ggml_litenpu
ifeq ($(filter /%,$(OUT_DIR)),)
  override OUT_DIR := $(abspath $(REPO_ROOT)/$(OUT_DIR))
else
  override OUT_DIR := $(abspath $(OUT_DIR))
endif

DRIVER_DIR ?= $(BUILD_BASE)/driver_prod
ifeq ($(filter /%,$(DRIVER_DIR)),)
  override DRIVER_DIR := $(abspath $(REPO_ROOT)/$(DRIVER_DIR))
else
  override DRIVER_DIR := $(abspath $(DRIVER_DIR))
endif

LLAMA_CPP_DIR ?= $(BUILD_BASE)/llama.cpp
ifeq ($(filter /%,$(LLAMA_CPP_DIR)),)
  override LLAMA_CPP_DIR := $(abspath $(REPO_ROOT)/$(LLAMA_CPP_DIR))
else
  override LLAMA_CPP_DIR := $(abspath $(LLAMA_CPP_DIR))
endif

LLAMA_CPP_BUILD_DIR ?= $(LLAMA_CPP_DIR)/build
ifeq ($(filter /%,$(LLAMA_CPP_BUILD_DIR)),)
  override LLAMA_CPP_BUILD_DIR := $(abspath $(REPO_ROOT)/$(LLAMA_CPP_BUILD_DIR))
else
  override LLAMA_CPP_BUILD_DIR := $(abspath $(LLAMA_CPP_BUILD_DIR))
endif

GGML_LIB_DIR := $(firstword $(wildcard $(LLAMA_CPP_BUILD_DIR)/bin $(LLAMA_CPP_BUILD_DIR)/ggml/src))
GGML_BASE_SO := $(wildcard $(GGML_LIB_DIR)/libggml-base.so*)

HOST_ARCH := $(shell uname -m)
ifeq ($(origin LITENPU_GGML_SIMD_FLAGS),undefined)
  ifeq ($(HOST_ARCH),x86_64)
    LITENPU_GGML_SIMD_FLAGS := -mavx2 -mfma -mf16c
  else
    LITENPU_GGML_SIMD_FLAGS :=
  endif
endif

OBJ_DIR   := $(OUT_DIR)/obj
PLUGIN_SO := $(OUT_DIR)/libggml-litenpu.so

COMMON_CFLAGS := -std=c99 -O3 $(LITENPU_GGML_SIMD_FLAGS) -fPIC -Wall -Wextra -Werror \
                 -I$(REPO_ROOT)/driver/include \
                 -I$(REPO_ROOT)/adapters/common \
                 $(EXTRA_CFLAGS)

PLUGIN_CXXFLAGS := -std=c++17 -O3 $(LITENPU_GGML_SIMD_FLAGS) -fPIC -Wall -Wextra -Werror \
                   -DGGML_BACKEND_DL -DGGML_BACKEND_SHARED -DGGML_BACKEND_BUILD \
                   -I$(REPO_ROOT)/driver/include \
                   -I$(REPO_ROOT)/adapters/common \
                   -I$(HERE) \
                   -I$(LLAMA_CPP_DIR)/ggml/include \
                   -I$(LLAMA_CPP_DIR)/ggml/src \
                   $(EXTRA_CXXFLAGS)

PLUGIN_LDFLAGS := -shared -Wl,-soname,libggml-litenpu.so -Wl,-rpath,'$$ORIGIN' \
                  -L$(DRIVER_DIR) -llitenpu \
                  $(if $(GGML_BASE_SO),-L$(GGML_LIB_DIR) -lggml-base,) \
                  -pthread -lm $(EXTRA_LDFLAGS)

CXX_SRCS := $(HERE)/ggml_litenpu.cpp \
            $(HERE)/ggml_litenpu_buffer.cpp \
            $(HERE)/ggml_litenpu_plan_cache.cpp \
            $(HERE)/ggml_litenpu_moe.cpp

CXX_OBJS := $(patsubst $(HERE)/%.cpp,$(OBJ_DIR)/%.o,$(CXX_SRCS))
C_OBJS   := $(OBJ_DIR)/litenpu_w4_repack.o \
            $(OBJ_DIR)/litenpu_moe_cache.o

HDR_DEPS := $(HERE)/ggml_litenpu_internal.h \
            $(REPO_ROOT)/driver/include/litenpu.h \
            $(REPO_ROOT)/driver/include/litenpu_hw_info.h \
            $(REPO_ROOT)/adapters/common/litenpu_w4_repack.h \
            $(REPO_ROOT)/adapters/common/litenpu_ggml_quant_simd.h \
            $(REPO_ROOT)/adapters/common/litenpu_moe_cache.h

.PHONY: all plugin clean

all: plugin

plugin: $(PLUGIN_SO)

$(OUT_DIR) $(OBJ_DIR):
	@mkdir -p $@

$(OBJ_DIR)/litenpu_w4_repack.o: $(REPO_ROOT)/adapters/common/litenpu_w4_repack.c $(REPO_ROOT)/adapters/common/litenpu_w4_repack.h $(REPO_ROOT)/driver/include/litenpu.h | $(OBJ_DIR)
	$(CC) $(COMMON_CFLAGS) -c $< -o $@

$(OBJ_DIR)/litenpu_moe_cache.o: $(REPO_ROOT)/adapters/common/litenpu_moe_cache.c $(REPO_ROOT)/adapters/common/litenpu_moe_cache.h $(REPO_ROOT)/adapters/common/litenpu_w4_repack.h $(REPO_ROOT)/driver/include/litenpu.h | $(OBJ_DIR)
	$(CC) $(COMMON_CFLAGS) -c $< -o $@

$(OBJ_DIR)/%.o: $(HERE)/%.cpp $(HDR_DEPS) | $(OBJ_DIR)
	$(CXX) $(PLUGIN_CXXFLAGS) -c $< -o $@

$(PLUGIN_SO): $(CXX_OBJS) $(C_OBJS) | $(OUT_DIR)
	$(CXX) $(CXX_OBJS) $(C_OBJS) -o $@ $(PLUGIN_LDFLAGS)

clean:
	$(RM) -rf $(OBJ_DIR) $(PLUGIN_SO)
