#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
# Unified host / RISC-V Linux driver, ExecuTorch backend, and ONNX Runtime plugin Makefile.
# Uses `${CC:-gcc}`, `${CXX:-g++}`, `${AR:-ar}`, and `${LITENPU_BUILD_DIR:-build}` with zero
# hardcoded absolute paths.
#

HERE      := $(patsubst %/,%,$(dir $(abspath $(lastword $(MAKEFILE_LIST)))))
REPO_ROOT := $(abspath $(HERE)/..)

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
  OUT_DIR ?= $(REPO_ROOT)/$(LITENPU_BUILD_DIR)/driver
else
  OUT_DIR ?= $(LITENPU_BUILD_DIR)/driver
endif
# Resolve relative OUT_DIR against REPO_ROOT (matching LITENPU_BUILD_DIR) so `make -C driver` stays repo-relative.
ifeq ($(filter /%,$(OUT_DIR)),)
  override OUT_DIR := $(abspath $(REPO_ROOT)/$(OUT_DIR))
else
  override OUT_DIR := $(abspath $(OUT_DIR))
endif
OBJ_DIR := $(OUT_DIR)/obj

COMMON_SRCS := $(sort $(wildcard $(HERE)/common/*.c))
BACKEND_SRCS := \
	$(HERE)/backends/linux_platform.c \
	$(HERE)/backends/linux_backends_init.c \
	$(HERE)/backends/linux_file_io.c \
	$(HERE)/backends/backend_npu_dev.c \
	$(HERE)/backends/backend_linux_uio.c \
	$(HERE)/backends/backend_pcie.c \
	$(HERE)/backends/backend_mock.c \
	$(HERE)/backends/mock_tile_exec.c

COMMON_OBJS  := $(patsubst $(HERE)/common/%.c,$(OBJ_DIR)/common_%.o,$(COMMON_SRCS))
BACKEND_OBJS := $(patsubst $(HERE)/backends/%.c,$(OBJ_DIR)/backend_%.o,$(BACKEND_SRCS))
LIB_OBJS     := $(COMMON_OBJS) $(BACKEND_OBJS)

COMMON_CFLAGS  := -std=c99 -D_FILE_OFFSET_BITS=64 -O2 -fPIC -fvisibility=hidden -Wall -Wextra -Werror -DLITENPU_LINK_LINUX_BACKENDS -I$(HERE)/include -I$(HERE)/include/internal -I$(HERE)/common $(EXTRA_CFLAGS)
BACKEND_CFLAGS := -std=gnu99 -D_DEFAULT_SOURCE -D_POSIX_C_SOURCE=200809L -D_FILE_OFFSET_BITS=64 -O2 -fPIC -fvisibility=hidden -Wall -Wextra -Werror -I$(HERE)/include -I$(HERE)/include/internal -I$(HERE)/common -I$(HERE)/backends -I$(HERE)/kernel/include $(EXTRA_CFLAGS)
TOOL_CFLAGS    := -std=c11 -D_DEFAULT_SOURCE -D_POSIX_C_SOURCE=200809L -D_FILE_OFFSET_BITS=64 -O2 -Wall -Wextra -Werror -I$(HERE)/include $(EXTRA_CFLAGS)
ADAPTER_CFLAGS := -std=gnu99 -D_DEFAULT_SOURCE -D_POSIX_C_SOURCE=200809L -D_FILE_OFFSET_BITS=64 -O2 -fPIC -Wall -Wextra -Werror -I$(HERE)/include $(EXTRA_CFLAGS)
ADAPTER_CXXFLAGS := -std=c++17 -O2 -fPIC -Wall -Wextra -Werror -I$(HERE)/include -I$(REPO_ROOT)/adapters/executorch $(EXTRA_CXXFLAGS)
LDFLAGS_SHARED := -shared -fPIC -pthread -lm $(EXTRA_LDFLAGS)

HOST_ARCH       := $(shell uname -m)
CC_TARGET_ARCH  := $(firstword $(subst -, ,$(shell $(CC) -dumpmachine 2>/dev/null)))
PKG_CFG_SYSROOT := $(strip $(PKG_CONFIG_LIBDIR)$(PKG_CONFIG_SYSROOT_DIR))
ORT_POISON_FLAG := $(shell $(CC) -Werror -Wpoison-system-directories -E -x c /dev/null -o /dev/null >/dev/null 2>&1 && echo -Wno-poison-system-directories)

ORT_INCLUDE_DIR ?=
ifneq ($(strip $(ORT_INCLUDE_DIR)),)
  ORT_CFLAGS := -I$(ORT_INCLUDE_DIR)
else ifeq ($(if $(PKG_CFG_SYSROOT),,$(filter-out $(HOST_ARCH),$(CC_TARGET_ARCH))),)
  ORT_CFLAGS := $(shell pkg-config --cflags-only-I libonnxruntime 2>/dev/null)
else
  ORT_CFLAGS :=
endif
ifneq ($(strip $(ORT_CFLAGS)),)
  ORT_CFLAGS += $(ORT_POISON_FLAG)
endif

LIB_STATIC := $(OUT_DIR)/liblitenpu.a
LIB_SHARED := $(OUT_DIR)/liblitenpu.so

DIAG_SRC   := $(HERE)/tools/litenpu_diag.c
DIAG_OBJ   := $(OBJ_DIR)/tool_litenpu_diag.o
DIAG_BIN   := $(OUT_DIR)/litenpu_diag

ORT_PLUGIN_SRC := $(REPO_ROOT)/adapters/onnxruntime/litenpu_ort_custom_op.c
ORT_PLUGIN_OBJ := $(OBJ_DIR)/adapter_litenpu_ort_custom_op.o
ORT_PLUGIN_SO  := $(OUT_DIR)/liblitenpu_ort.so

ET_BACKEND_SRC := $(REPO_ROOT)/adapters/executorch/litenpu_et_backend.cpp
ET_BACKEND_OBJ := $(OBJ_DIR)/adapter_litenpu_et_backend.o
ET_BACKEND_LIB := $(OUT_DIR)/liblitenpu_et.a

.PHONY: all tools ort_plugin et_backend adapters clean

all: $(LIB_STATIC) $(LIB_SHARED) $(DIAG_BIN)

tools: $(DIAG_BIN)

ort_plugin: $(ORT_PLUGIN_SO)

et_backend: $(ET_BACKEND_LIB)

adapters: ort_plugin et_backend

$(OBJ_DIR) $(OUT_DIR):
	@mkdir -p $@

$(OBJ_DIR)/common_%.o: $(HERE)/common/%.c | $(OBJ_DIR)
	$(CC) $(COMMON_CFLAGS) -c $< -o $@

$(OBJ_DIR)/backend_%.o: $(HERE)/backends/%.c | $(OBJ_DIR)
	$(CC) $(BACKEND_CFLAGS) -c $< -o $@

$(LIB_STATIC): $(LIB_OBJS) | $(OUT_DIR)
	$(AR) rcs $@ $(LIB_OBJS)

$(LIB_SHARED): $(LIB_OBJS) $(HERE)/liblitenpu.map | $(OUT_DIR)
	$(CC) -shared -Wl,-soname,liblitenpu.so -Wl,--version-script=$(HERE)/liblitenpu.map -o $@ $(LIB_OBJS) -pthread -lm $(EXTRA_LDFLAGS)

$(DIAG_OBJ): $(DIAG_SRC) | $(OBJ_DIR)
	$(CC) $(TOOL_CFLAGS) -c $< -o $@

$(DIAG_BIN): $(DIAG_OBJ) $(LIB_SHARED) | $(OUT_DIR)
	$(CC) -O2 -o $@ $(DIAG_OBJ) -L$(OUT_DIR) -Wl,-rpath,'$$ORIGIN:$$ORIGIN/../lib' -llitenpu -pthread -lm $(EXTRA_LDFLAGS)

$(ORT_PLUGIN_OBJ): $(ORT_PLUGIN_SRC) $(REPO_ROOT)/adapters/onnxruntime/litenpu_ort_custom_op.h $(HERE)/include/litenpu.h | $(OBJ_DIR)
	$(CC) $(ADAPTER_CFLAGS) $(ORT_CFLAGS) -I$(REPO_ROOT)/adapters/onnxruntime -c $< -o $@

# `-z nodelete`: the plugin hands ORT pointers into its own `.data`/`.text` (`OrtCustomOp` descriptor, kernel
# callbacks), so a host `dlclose()` must never unmap it while ORT (or its sessions) may still call back.
$(ORT_PLUGIN_SO): $(ORT_PLUGIN_OBJ) $(LIB_SHARED) | $(OUT_DIR)
	$(CC) $(LDFLAGS_SHARED) -Wl,-z,nodelete -Wl,-rpath,'$$ORIGIN' -o $@ $(ORT_PLUGIN_OBJ) -L$(OUT_DIR) -llitenpu

$(ET_BACKEND_OBJ): $(ET_BACKEND_SRC) | $(OBJ_DIR)
	$(CXX) $(ADAPTER_CXXFLAGS) -c $< -o $@

$(ET_BACKEND_LIB): $(ET_BACKEND_OBJ) | $(OUT_DIR)
	$(AR) rcs $@ $(ET_BACKEND_OBJ)

clean:
	$(RM) -rf $(OBJ_DIR) $(LIB_STATIC) $(LIB_SHARED) $(DIAG_BIN) $(ORT_PLUGIN_SO) $(ET_BACKEND_LIB)
