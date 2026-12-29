#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
# Shared ONNX Runtime include/flag/linker detection for `driver/Makefile` and
# `adapters/onnxruntime/Makefile`. Resolves ORT include flags, pkg-config
# fallback (suppressed for cross-target builds), poison-directory workaround
# flags, linker flags, and C++ header availability with zero hardcoded paths.
#

ifeq ($(origin CC),default)
  CC := gcc
endif
ifeq ($(origin CXX),default)
  CXX := g++
endif

ORT_INCLUDE_DIR ?=
ORT_LIB_DIR     ?=

HOST_ARCH       := $(shell uname -m)
CC_TARGET_ARCH  := $(firstword $(subst -, ,$(shell $(CC) -dumpmachine 2>/dev/null)))
CXX_TARGET_ARCH := $(firstword $(subst -, ,$(shell $(CXX) -dumpmachine 2>/dev/null)))
PKG_CFG_SYSROOT := $(strip $(PKG_CONFIG_LIBDIR)$(PKG_CONFIG_SYSROOT_DIR))

ORT_POISON_FLAG := $(shell $(CC) -Werror -Wpoison-system-directories -E -x c /dev/null -o /dev/null >/dev/null 2>&1 && echo -Wno-poison-system-directories)
ORT_C_POISON    := $(ORT_POISON_FLAG)
ORT_CXX_POISON  := $(shell $(CXX) -Werror -Wpoison-system-directories -E -x c++ /dev/null -o /dev/null >/dev/null 2>&1 && echo -Wno-poison-system-directories)

ifneq ($(strip $(ORT_INCLUDE_DIR)),)
  ORT_CFLAGS   := -I$(ORT_INCLUDE_DIR)
  ORT_CXXFLAGS := -I$(ORT_INCLUDE_DIR)
else
  ifeq ($(if $(PKG_CFG_SYSROOT),,$(filter-out $(HOST_ARCH),$(CC_TARGET_ARCH))),)
    ORT_CFLAGS := $(shell pkg-config --cflags-only-I libonnxruntime 2>/dev/null)
  else
    ORT_CFLAGS :=
  endif
  ifeq ($(if $(PKG_CFG_SYSROOT),,$(filter-out $(HOST_ARCH),$(CXX_TARGET_ARCH))),)
    ORT_CXXFLAGS := $(shell pkg-config --cflags-only-I libonnxruntime 2>/dev/null)
  else
    ORT_CXXFLAGS :=
  endif
endif
ifneq ($(strip $(ORT_CFLAGS)),)
  ORT_CFLAGS   += $(ORT_C_POISON)
endif
ifneq ($(strip $(ORT_CXXFLAGS)),)
  ORT_CXXFLAGS += $(ORT_CXX_POISON)
endif

ifneq ($(strip $(ORT_LIB_DIR)),)
  ORT_LDFLAGS := -L$(ORT_LIB_DIR) -Wl,-rpath,$(ORT_LIB_DIR) -lonnxruntime
else
  ifeq ($(if $(PKG_CFG_SYSROOT),,$(filter-out $(HOST_ARCH),$(CXX_TARGET_ARCH))),)
    ORT_PKG_LIBS := $(shell pkg-config --libs libonnxruntime 2>/dev/null)
  else
    ORT_PKG_LIBS :=
  endif
  ORT_LDFLAGS  := $(if $(strip $(ORT_PKG_LIBS)),$(ORT_PKG_LIBS),-lonnxruntime)
endif

HAS_ORT_CXX := $(shell printf '%s\n' \
  '#if defined(__has_include) && (__has_include(<onnxruntime_cxx_api.h>) || __has_include(<onnxruntime/onnxruntime_cxx_api.h>))' \
  'int ok;' \
  '#else' \
  '#error missing' \
  '#endif' | $(CXX) $(ORT_CXXFLAGS) -E -x c++ - >/dev/null 2>&1 && echo 1)

HAS_ORT_EP_API := $(shell printf '%s\n' \
  '#include <stdbool.h>' \
  '#include <stddef.h>' \
  '#include <stdint.h>' \
  '#if defined(__has_include)' \
  '#  if __has_include(<onnxruntime_ep_c_api.h>) && __has_include(<onnxruntime_c_api.h>)' \
  '#    include <onnxruntime_c_api.h>' \
  '#  elif __has_include(<onnxruntime/onnxruntime_ep_c_api.h>) && __has_include(<onnxruntime/onnxruntime_c_api.h>)' \
  '#    include <onnxruntime/onnxruntime_c_api.h>' \
  '#  else' \
  '#    error missing onnxruntime_ep_c_api.h' \
  '#  endif' \
  '#else' \
  '#  include <onnxruntime_c_api.h>' \
  '#endif' \
  '#if !defined(ORT_API_VERSION) || (ORT_API_VERSION < 23)' \
  '#  error ORT_API_VERSION < 23' \
  '#endif' \
  'static void _litenpu_ort_ep_probe(const OrtApiBase *b) {' \
  '  const OrtApi *a = b->GetApi(ORT_API_VERSION);' \
  '  const OrtEpApi *e = a->GetEpApi();' \
  '  CreateEpApiFactoriesFn cf = (CreateEpApiFactoriesFn)0;' \
  '  ReleaseEpApiFactoryFn rf = (ReleaseEpApiFactoryFn)0;' \
  '  OrtEpFactory f; OrtEp ep; OrtDataTransferImpl dt; OrtNodeComputeInfo nci;' \
  '  f.ort_version_supported = ORT_API_VERSION; f.CreateAllocator = 0; f.ReleaseAllocator = 0; f.CreateDataTransfer = 0;' \
  '  ep.ort_version_supported = ORT_API_VERSION; ep.GetCapability = 0; ep.Compile = 0; ep.CreateAllocator = 0;' \
  '  dt.ort_version_supported = ORT_API_VERSION; dt.CanCopy = 0; dt.CopyTensors = 0;' \
  '  nci.ort_version_supported = ORT_API_VERSION; nci.CreateState = 0; nci.Compute = 0; nci.ReleaseState = 0;' \
  '  (void)e; (void)cf; (void)rf; (void)f; (void)ep; (void)dt; (void)nci;' \
  '}' | $(CC) $(ORT_CFLAGS) -std=gnu99 -fsyntax-only -x c - >/dev/null 2>&1 && echo 1)
