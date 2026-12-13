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

DRV_DIR ?= $(OUT_DIR)
OBJ_DIR := $(OUT_DIR)/obj

ORT_INCLUDE_DIR ?=
ORT_LIB_DIR     ?=

ifneq ($(strip $(ORT_INCLUDE_DIR)),)
  ORT_C_POISON   := $(shell $(CC) -Werror -Wpoison-system-directories -E -x c /dev/null -o /dev/null >/dev/null 2>&1 && echo -Wno-poison-system-directories)
  ORT_CXX_POISON := $(shell $(CXX) -Werror -Wpoison-system-directories -E -x c++ /dev/null -o /dev/null >/dev/null 2>&1 && echo -Wno-poison-system-directories)
  ORT_CFLAGS     := -I$(ORT_INCLUDE_DIR) $(ORT_C_POISON)
  ORT_CXXFLAGS   := -I$(ORT_INCLUDE_DIR) $(ORT_CXX_POISON)
else
  ORT_PKG_CFLAGS := $(shell pkg-config --cflags-only-I libonnxruntime 2>/dev/null)
  ORT_CFLAGS     := $(ORT_PKG_CFLAGS)
  ORT_CXXFLAGS   := $(ORT_PKG_CFLAGS)
endif

ifneq ($(strip $(ORT_LIB_DIR)),)
  ORT_LDFLAGS := -L$(ORT_LIB_DIR) -Wl,-rpath,$(ORT_LIB_DIR) -lonnxruntime
else
  ORT_PKG_LIBS := $(shell pkg-config --libs libonnxruntime 2>/dev/null)
  ORT_LDFLAGS  := $(if $(strip $(ORT_PKG_LIBS)),$(ORT_PKG_LIBS),-lonnxruntime)
endif

HAS_ORT_CXX := $(shell printf '%s\n' \
  '#if defined(__has_include) && (__has_include(<onnxruntime_cxx_api.h>) || __has_include(<onnxruntime/onnxruntime_cxx_api.h>))' \
  'int ok;' \
  '#else' \
  '#error missing' \
  '#endif' | $(CXX) $(ORT_CXXFLAGS) -E -x c++ - >/dev/null 2>&1 && echo 1)

C_FLAGS   := -std=c99 -D_POSIX_C_SOURCE=200809L -D_FILE_OFFSET_BITS=64 -O2 -Wall -Wextra -Werror \
             -I$(REPO_ROOT)/driver/include -I$(HERE) $(ORT_CFLAGS) $(EXTRA_CFLAGS)
CXX_FLAGS := -std=c++17 -O2 -Wall -Wextra -Werror $(ORT_CXXFLAGS) $(EXTRA_CXXFLAGS)

PLUGIN_SO   := $(DRV_DIR)/liblitenpu_ort.so
RUNNER_C    := $(OUT_DIR)/ort_plugin_runner_c
RUNNER_CPP  := $(OUT_DIR)/ort_runner

.PHONY: all plugin runner_c runner_cpp clean

all: plugin runner_c $(if $(HAS_ORT_CXX),runner_cpp)

$(OUT_DIR) $(OBJ_DIR):
	@mkdir -p $@

plugin:
	$(MAKE) -C $(REPO_ROOT)/driver OUT_DIR=$(DRV_DIR) CC=$(CC) AR=$(AR) ORT_INCLUDE_DIR="$(ORT_INCLUDE_DIR)" all ort_plugin

runner_c: $(RUNNER_C)

runner_cpp: $(RUNNER_CPP)

$(RUNNER_C): $(HERE)/ort_plugin_runner_c.c $(HERE)/litenpu_ort_custom_op.h $(REPO_ROOT)/driver/include/litenpu.h | $(OUT_DIR)
	$(CC) $(C_FLAGS) $< -o $@ -Wl,-rpath,'$$ORIGIN' -ldl -pthread -lm $(EXTRA_LDFLAGS)

$(RUNNER_CPP): $(HERE)/ort_runner.cpp | $(OUT_DIR)
	$(CXX) $(CXX_FLAGS) $< -o $@ $(ORT_LDFLAGS) -pthread $(EXTRA_LDFLAGS)

clean:
	$(RM) -rf $(OBJ_DIR) $(RUNNER_C) $(RUNNER_CPP)
