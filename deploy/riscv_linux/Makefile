#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
# Build `litenpu_demo`, `litenpu_post`, and `litenpu_monitor` dynamically linked
# against `liblitenpu.so`.
# Supports `CC`, `DRIVER_DIR`, `OUT_DIR`, `EXTRA_CFLAGS`, and `EXTRA_LDFLAGS`
# with zero hardcoded absolute paths.
#

HERE      := $(patsubst %/,%,$(dir $(abspath $(lastword $(MAKEFILE_LIST)))))
REPO_ROOT := $(abspath $(HERE)/../..)

ifeq ($(origin CC),default)
  CC := gcc
endif

LITENPU_BUILD_DIR ?= build
ifeq ($(filter /%,$(LITENPU_BUILD_DIR)),)
  DRIVER_DIR ?= $(REPO_ROOT)/$(LITENPU_BUILD_DIR)/driver
  OUT_DIR    ?= $(REPO_ROOT)/$(LITENPU_BUILD_DIR)/demo_riscv_linux
else
  DRIVER_DIR ?= $(LITENPU_BUILD_DIR)/driver
  OUT_DIR    ?= $(LITENPU_BUILD_DIR)/demo_riscv_linux
endif

CFLAGS := -std=c11 -D_DEFAULT_SOURCE -D_POSIX_C_SOURCE=200809L -D_FILE_OFFSET_BITS=64 \
          -O2 -Wall -Wextra -Werror -I$(REPO_ROOT)/driver/include $(EXTRA_CFLAGS)

SRC            := $(REPO_ROOT)/software/demo_linux/demo_linux_main.c
POST_SRC       := $(REPO_ROOT)/software/post_linux/post_linux_main.c
MONITOR_SRC    := $(REPO_ROOT)/software/monitor/litenpu_monitor_main.c
LIB_SHARED     := $(DRIVER_DIR)/liblitenpu.so
TARGET         := $(OUT_DIR)/litenpu_demo
TARGET_POST    := $(OUT_DIR)/litenpu_post
TARGET_MONITOR := $(OUT_DIR)/litenpu_monitor

.PHONY: all clean

all: $(TARGET) $(TARGET_POST) $(TARGET_MONITOR)

$(OUT_DIR):
	@mkdir -p $@

$(LIB_SHARED):
	$(MAKE) -C $(REPO_ROOT)/driver OUT_DIR=$(DRIVER_DIR) CC=$(CC)

$(TARGET): $(SRC) $(LIB_SHARED) | $(OUT_DIR)
	$(CC) $(CFLAGS) $< -o $@ -L$(DRIVER_DIR) -Wl,-rpath,'$$ORIGIN' -llitenpu -pthread -lm $(EXTRA_LDFLAGS)

$(TARGET_POST): $(POST_SRC) $(LIB_SHARED) | $(OUT_DIR)
	$(CC) $(CFLAGS) $< -o $@ -L$(DRIVER_DIR) -Wl,-rpath,'$$ORIGIN' -llitenpu -pthread -lm $(EXTRA_LDFLAGS)

$(TARGET_MONITOR): $(MONITOR_SRC) $(LIB_SHARED) | $(OUT_DIR)
	$(CC) $(CFLAGS) $< -o $@ -L$(DRIVER_DIR) -Wl,-rpath,'$$ORIGIN' -llitenpu -pthread -lm $(EXTRA_LDFLAGS)

clean:
	$(RM) -f $(TARGET) $(TARGET_POST) $(TARGET_MONITOR)
