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

include $(HERE)/sources.mk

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
MODE_STAMP := $(OUT_DIR)/.backend_mode

COMMON_SRCS := $(LITENPU_DRIVER_COMMON_SRCS)
BACKEND_SRCS := $(LITENPU_DRIVER_BACKEND_PROD_SRCS)
ifeq ($(LITENPU_ENABLE_MOCK_BACKEND),1)
  BACKEND_SRCS += $(LITENPU_DRIVER_BACKEND_MOCK_SRCS)
  MOCK_BACKEND_CFLAGS := -DLITENPU_ENABLE_MOCK_BACKEND=1
  BACKEND_MODE := mock
  OBJ_DIR := $(OUT_DIR)/obj_mock
else
  MOCK_BACKEND_CFLAGS :=
  BACKEND_MODE := prod
  OBJ_DIR := $(OUT_DIR)/obj
endif
ALL_OBJ_DIRS := $(OUT_DIR)/obj $(OUT_DIR)/obj_mock

COMMON_OBJS  := $(patsubst $(HERE)/common/%.c,$(OBJ_DIR)/common_%.o,$(COMMON_SRCS))
BACKEND_OBJS := $(patsubst $(HERE)/backends/%.c,$(OBJ_DIR)/backend_%.o,$(BACKEND_SRCS))
LIB_OBJS     := $(COMMON_OBJS) $(BACKEND_OBJS)

COMMON_CFLAGS  := -std=c99 -D_FILE_OFFSET_BITS=64 -O2 -fPIC -fvisibility=hidden -Wall -Wextra -Werror -DLITENPU_BUILD_LINUX_LIBRARY=1 $(MOCK_BACKEND_CFLAGS) -I$(HERE)/include -I$(HERE)/include/internal -I$(HERE)/common $(EXTRA_CFLAGS)
BACKEND_CFLAGS := -std=gnu99 -D_DEFAULT_SOURCE -D_POSIX_C_SOURCE=200809L -D_FILE_OFFSET_BITS=64 -O2 -fPIC -fvisibility=hidden -Wall -Wextra -Werror $(MOCK_BACKEND_CFLAGS) -I$(HERE)/include -I$(HERE)/include/internal -I$(HERE)/common -I$(HERE)/backends -I$(HERE)/kernel/include $(EXTRA_CFLAGS)
TOOL_CFLAGS    := -std=c11 -D_DEFAULT_SOURCE -D_POSIX_C_SOURCE=200809L -D_FILE_OFFSET_BITS=64 -O2 -Wall -Wextra -Werror -I$(HERE)/include $(EXTRA_CFLAGS)
ADAPTER_CFLAGS := -std=gnu99 -D_DEFAULT_SOURCE -D_POSIX_C_SOURCE=200809L -D_FILE_OFFSET_BITS=64 -O2 -fPIC -Wall -Wextra -Werror -I$(HERE)/include $(EXTRA_CFLAGS)
ADAPTER_CXXFLAGS := -std=c++17 -O2 -fPIC -Wall -Wextra -Werror -I$(HERE)/include -I$(REPO_ROOT)/adapters/executorch $(EXTRA_CXXFLAGS)
LDFLAGS_SHARED := -shared -fPIC -pthread -lm $(EXTRA_LDFLAGS)

# Shared ONNX Runtime include/flag/linker detection (`driver/ort.mk`).
include $(HERE)/ort.mk

LIB_STATIC := $(OUT_DIR)/liblitenpu.a
LIB_SHARED := $(OUT_DIR)/liblitenpu.so

DIAG_SRC   := $(HERE)/tools/litenpu_diag.c
DIAG_OBJ   := $(OBJ_DIR)/tool_litenpu_diag.o
DIAG_BIN   := $(OUT_DIR)/litenpu_diag

ORT_ADAPTER_DIR := $(REPO_ROOT)/adapters/onnxruntime

ORT_PLUGIN_SRC := $(ORT_ADAPTER_DIR)/litenpu_ort_custom_op.c
ORT_PLUGIN_OBJ := $(OBJ_DIR)/adapter_litenpu_ort_custom_op.o
ORT_PLUGIN_SO  := $(OUT_DIR)/liblitenpu_ort.so

ORT_PLUGIN_EP_CUSTOM_OBJ   := $(OBJ_DIR)/adapter_ep_litenpu_ort_custom_op.o
ORT_PLUGIN_EP_EPC_OBJ      := $(OBJ_DIR)/adapter_ep_litenpu_ort_ep_context.o
ORT_PLUGIN_EP_ALLOC_OBJ    := $(OBJ_DIR)/adapter_ep_litenpu_ort_ep_alloc.o
ORT_PLUGIN_EP_TRANSFER_OBJ := $(OBJ_DIR)/adapter_ep_litenpu_ort_ep_transfer.o
ORT_PLUGIN_EP_MAIN_OBJ     := $(OBJ_DIR)/adapter_ep_litenpu_ort_ep.o
ORT_PLUGIN_EP_OBJS         := $(ORT_PLUGIN_EP_CUSTOM_OBJ) \
                              $(ORT_PLUGIN_EP_EPC_OBJ) \
                              $(ORT_PLUGIN_EP_ALLOC_OBJ) \
                              $(ORT_PLUGIN_EP_TRANSFER_OBJ) \
                              $(ORT_PLUGIN_EP_MAIN_OBJ)
ORT_PLUGIN_EP_SO           := $(OUT_DIR)/liblitenpu_ort_ep.so

ET_BACKEND_SRC := $(REPO_ROOT)/adapters/executorch/litenpu_et_backend.cpp
ET_BACKEND_OBJ := $(OBJ_DIR)/adapter_litenpu_et_backend.o
ET_BACKEND_LIB := $(OUT_DIR)/liblitenpu_et.a

.PHONY: all tools ort_plugin ort_plugin_ep et_backend adapters print_ort_ep_api clean FORCE

all: $(LIB_STATIC) $(LIB_SHARED) $(DIAG_BIN)

tools: $(DIAG_BIN)

ort_plugin: $(ORT_PLUGIN_SO)

ifeq ($(strip $(HAS_ORT_EP_API)),)
ort_plugin_ep:
	@printf '%s\n' \
		"ERROR: ort_plugin_ep requires ONNX Runtime >= 1.23.0 C Plugin EP headers (onnxruntime_ep_c_api.h)." \
		"       Set ORT_INCLUDE_DIR to an ORT >= 1.23.0 SDK include directory (or run 'source env.sh')." >&2
	@exit 1
else
ort_plugin_ep: $(ORT_PLUGIN_EP_SO)
endif

et_backend: $(ET_BACKEND_LIB)

adapters: ort_plugin et_backend

# Print 1 when ONNX Runtime >= 1.23.0 Plugin EP headers are available (deploy scripts probe this).
print_ort_ep_api:
	@printf '%s\n' "$(HAS_ORT_EP_API)"

$(OBJ_DIR) $(OUT_DIR):
	@mkdir -p $@

FORCE:

# Force a relink when the backend mode toggles in an existing OUT_DIR without `clean`.
# The stamp only changes mtime when the mode string actually differs.
$(MODE_STAMP): FORCE | $(OUT_DIR)
	@if [ ! -f "$@" ] || [ "$$(cat "$@")" != "$(BACKEND_MODE)" ]; then \
		printf '%s\n' "$(BACKEND_MODE)" > "$@"; \
	fi

$(OBJ_DIR)/common_%.o: $(HERE)/common/%.c | $(OBJ_DIR)
	$(CC) $(COMMON_CFLAGS) -c $< -o $@

$(OBJ_DIR)/backend_%.o: $(HERE)/backends/%.c | $(OBJ_DIR)
	$(CC) $(BACKEND_CFLAGS) -c $< -o $@

$(LIB_STATIC): $(LIB_OBJS) $(MODE_STAMP) | $(OUT_DIR)
	$(RM) $@
	$(AR) rcs $@ $(LIB_OBJS)

$(LIB_SHARED): $(LIB_OBJS) $(MODE_STAMP) $(HERE)/liblitenpu.map | $(OUT_DIR)
	$(RM) $@
	$(CC) -shared -Wl,-soname,liblitenpu.so -Wl,--version-script=$(HERE)/liblitenpu.map -o $@ $(LIB_OBJS) -pthread -lm $(EXTRA_LDFLAGS)

$(DIAG_OBJ): $(DIAG_SRC) | $(OBJ_DIR)
	$(CC) $(TOOL_CFLAGS) -c $< -o $@

$(DIAG_BIN): $(DIAG_OBJ) $(LIB_SHARED) | $(OUT_DIR)
	$(CC) -O2 -o $@ $(DIAG_OBJ) -L$(OUT_DIR) -Wl,-rpath,'$$ORIGIN:$$ORIGIN/../lib' -llitenpu -pthread -lm $(EXTRA_LDFLAGS)

$(ORT_PLUGIN_OBJ): $(ORT_PLUGIN_SRC) $(ORT_ADAPTER_DIR)/litenpu_ort_custom_op.h $(ORT_ADAPTER_DIR)/litenpu_ort_shared_core.h $(ORT_ADAPTER_DIR)/litenpu_ort_simd.h $(HERE)/include/litenpu.h | $(OBJ_DIR)
	$(CC) $(ADAPTER_CFLAGS) $(ORT_CFLAGS) -I$(ORT_ADAPTER_DIR) -c $< -o $@

# `-z nodelete`: the plugin hands ORT pointers into its own `.data`/`.text` (`OrtCustomOp` descriptor, kernel
# callbacks), so a host `dlclose()` must never unmap it while ORT (or its sessions) may still call back.
$(ORT_PLUGIN_SO): $(ORT_PLUGIN_OBJ) $(LIB_SHARED) | $(OUT_DIR)
	$(CC) $(LDFLAGS_SHARED) -Wl,-z,nodelete -Wl,-rpath,'$$ORIGIN' -o $@ $(ORT_PLUGIN_OBJ) -L$(OUT_DIR) -llitenpu

$(ORT_PLUGIN_EP_CUSTOM_OBJ): $(ORT_ADAPTER_DIR)/litenpu_ort_custom_op.c $(ORT_ADAPTER_DIR)/litenpu_ort_custom_op.h $(ORT_ADAPTER_DIR)/litenpu_ort_shared_core.h $(ORT_ADAPTER_DIR)/litenpu_ort_simd.h $(ORT_ADAPTER_DIR)/litenpu_ort_ep_context.h $(ORT_ADAPTER_DIR)/_ep_context_gen.h $(HERE)/include/litenpu.h | $(OBJ_DIR)
	$(CC) $(ADAPTER_CFLAGS) $(ORT_CFLAGS) -DLITENPU_ORT_BUILD_PLUGIN_EP=1 -I$(ORT_ADAPTER_DIR) -c $< -o $@

$(ORT_PLUGIN_EP_EPC_OBJ): $(ORT_ADAPTER_DIR)/litenpu_ort_ep_context.c $(ORT_ADAPTER_DIR)/litenpu_ort_ep_context.h $(ORT_ADAPTER_DIR)/_ep_context_gen.h $(HERE)/include/litenpu.h $(HERE)/include/litenpu_hw_info.h | $(OBJ_DIR)
	$(CC) $(ADAPTER_CFLAGS) -fvisibility=hidden -I$(ORT_ADAPTER_DIR) -c $< -o $@

$(ORT_PLUGIN_EP_ALLOC_OBJ): $(ORT_ADAPTER_DIR)/litenpu_ort_ep_alloc.c $(ORT_ADAPTER_DIR)/litenpu_ort_ep_alloc.h $(ORT_ADAPTER_DIR)/litenpu_ort_shared_core.h $(HERE)/include/litenpu.h | $(OBJ_DIR)
	$(CC) $(ADAPTER_CFLAGS) -fvisibility=hidden $(ORT_CFLAGS) -DLITENPU_ORT_BUILD_PLUGIN_EP=1 -I$(ORT_ADAPTER_DIR) -c $< -o $@

$(ORT_PLUGIN_EP_TRANSFER_OBJ): $(ORT_ADAPTER_DIR)/litenpu_ort_ep_transfer.c $(ORT_ADAPTER_DIR)/litenpu_ort_ep_transfer.h $(ORT_ADAPTER_DIR)/litenpu_ort_shared_core.h $(HERE)/include/litenpu.h | $(OBJ_DIR)
	$(CC) $(ADAPTER_CFLAGS) -fvisibility=hidden $(ORT_CFLAGS) -DLITENPU_ORT_BUILD_PLUGIN_EP=1 -I$(ORT_ADAPTER_DIR) -c $< -o $@

$(ORT_PLUGIN_EP_MAIN_OBJ): $(ORT_ADAPTER_DIR)/litenpu_ort_ep.c $(ORT_ADAPTER_DIR)/litenpu_ort_ep.h $(ORT_ADAPTER_DIR)/litenpu_ort_ep_alloc.h $(ORT_ADAPTER_DIR)/litenpu_ort_ep_transfer.h $(ORT_ADAPTER_DIR)/litenpu_ort_shared_core.h $(ORT_ADAPTER_DIR)/litenpu_ort_ep_context.h $(ORT_ADAPTER_DIR)/_ep_context_gen.h $(HERE)/include/litenpu.h | $(OBJ_DIR)
	$(CC) $(ADAPTER_CFLAGS) -fvisibility=hidden $(ORT_CFLAGS) -DLITENPU_ORT_BUILD_PLUGIN_EP=1 -I$(ORT_ADAPTER_DIR) -c $< -o $@

# Never link `-lonnxruntime`: Plugin EP obtains OrtApi/OrtEpApi dynamically from CreateEpFactories(ort_api_base).
$(ORT_PLUGIN_EP_SO): $(ORT_PLUGIN_EP_OBJS) $(LIB_SHARED) | $(OUT_DIR)
	$(CC) $(LDFLAGS_SHARED) -Wl,-z,nodelete -Wl,-rpath,'$$ORIGIN' -o $@ $(ORT_PLUGIN_EP_OBJS) -L$(OUT_DIR) -llitenpu

$(ET_BACKEND_OBJ): $(ET_BACKEND_SRC) | $(OBJ_DIR)
	$(CXX) $(ADAPTER_CXXFLAGS) -c $< -o $@

$(ET_BACKEND_LIB): $(ET_BACKEND_OBJ) | $(OUT_DIR)
	$(AR) rcs $@ $(ET_BACKEND_OBJ)

clean:
	$(RM) -rf $(ALL_OBJ_DIRS) $(MODE_STAMP) $(LIB_STATIC) $(LIB_SHARED) $(DIAG_BIN) $(ORT_PLUGIN_SO) $(ORT_PLUGIN_EP_SO) $(ET_BACKEND_LIB)
