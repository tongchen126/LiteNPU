#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
# Unified driver source manifest shared by `driver/Makefile`, `driver/kernel/Makefile`,
# and `deploy/baremetal/Makefile` (`deploy/pcie_linux/Makefile` tracks it as a dependency).
# All paths are resolved from this manifest's own directory so `include` works from any
# working directory or `make -C`.
#

LITENPU_DRIVER_DIR := $(patsubst %/,%,$(dir $(abspath $(lastword $(MAKEFILE_LIST)))))

# Shared OS-free C99 runtime sources (`driver/common/`).
LITENPU_DRIVER_COMMON_SRCS := $(sort $(wildcard $(LITENPU_DRIVER_DIR)/common/*.c))
LITENPU_DRIVER_COMMON_HDRS := $(sort $(wildcard $(LITENPU_DRIVER_DIR)/common/*.h))

# Production Linux userspace backends: NPU character-device kernel-driver backend + Linux glue.
LITENPU_DRIVER_BACKEND_PROD_SRCS := \
	$(LITENPU_DRIVER_DIR)/backends/linux_platform.c \
	$(LITENPU_DRIVER_DIR)/backends/linux_backends_init.c \
	$(LITENPU_DRIVER_DIR)/backends/linux_file_io.c \
	$(LITENPU_DRIVER_DIR)/backends/backend_npu_dev.c

# Optional host/test-only mock backend (`mock://`, opt-in via `LITENPU_ENABLE_MOCK_BACKEND=1`).
LITENPU_DRIVER_BACKEND_MOCK_SRCS := \
	$(LITENPU_DRIVER_DIR)/backends/backend_mock.c \
	$(LITENPU_DRIVER_DIR)/backends/mock_tile_exec.c

# Freestanding bare-metal LiteX backend (`baremetal://`).
LITENPU_DRIVER_BACKEND_BAREMETAL_SRCS := \
	$(LITENPU_DRIVER_DIR)/backends/backend_baremetal.c

# Minimal freestanding common subset staged into the Linux kernel module build.
LITENPU_DRIVER_KERNEL_SHARED_SRCS := \
	$(LITENPU_DRIVER_DIR)/common/litenpu_bo.c \
	$(LITENPU_DRIVER_DIR)/common/litenpu_reloc_binding.c \
	$(LITENPU_DRIVER_DIR)/common/litenpu_scheduler.c \
	$(LITENPU_DRIVER_DIR)/common/litenpu_scheduler_wait.c
LITENPU_DRIVER_KERNEL_SHARED_HDRS := \
	$(LITENPU_DRIVER_DIR)/common/litenpu_internal.h

# Explicit internal declaration headers required to compile the kernel shared subset
# (no wildcard staging; excludes userspace-only runner/session/context/exec/validator headers).
LITENPU_DRIVER_KERNEL_SHARED_INTERNAL_HDRS := \
	$(LITENPU_DRIVER_DIR)/include/internal/litenpu_backend.h \
	$(LITENPU_DRIVER_DIR)/include/internal/litenpu_bo.h \
	$(LITENPU_DRIVER_DIR)/include/internal/litenpu_capability_gen.h \
	$(LITENPU_DRIVER_DIR)/include/internal/litenpu_cmd_builder.h \
	$(LITENPU_DRIVER_DIR)/include/internal/litenpu_driver.h \
	$(LITENPU_DRIVER_DIR)/include/internal/litenpu_hw_desc_contract_gen.h \
	$(LITENPU_DRIVER_DIR)/include/internal/litenpu_hw_regs.h \
	$(LITENPU_DRIVER_DIR)/include/internal/litenpu_package.h \
	$(LITENPU_DRIVER_DIR)/include/internal/litenpu_plan.h \
	$(LITENPU_DRIVER_DIR)/include/internal/litenpu_plan_contract_gen.h \
	$(LITENPU_DRIVER_DIR)/include/internal/litenpu_plan_loader.h \
	$(LITENPU_DRIVER_DIR)/include/internal/litenpu_pool.h \
	$(LITENPU_DRIVER_DIR)/include/internal/litenpu_pool_impl.h \
	$(LITENPU_DRIVER_DIR)/include/internal/litenpu_reloc.h \
	$(LITENPU_DRIVER_DIR)/include/internal/litenpu_reloc_binding.h \
	$(LITENPU_DRIVER_DIR)/include/internal/litenpu_runtime_config.h \
	$(LITENPU_DRIVER_DIR)/include/internal/litenpu_scheduler.h \
	$(LITENPU_DRIVER_DIR)/include/internal/litenpu_scheduler_internal.h \
	$(LITENPU_DRIVER_DIR)/include/internal/litenpu_types.h
