#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
# Standalone CMake build for the external `llama.cpp` ggml plugin backend
# (`libggml-litenpu.so`). Zero hardcoded absolute paths.
#

cmake_minimum_required(VERSION 3.18)
project(ggml_litenpu LANGUAGES C CXX)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

get_filename_component(LITENPU_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)

if(NOT DEFINED LITENPU_BUILD_DIR)
    if(DEFINED ENV{LITENPU_BUILD_DIR} AND NOT "$ENV{LITENPU_BUILD_DIR}" STREQUAL "")
        set(LITENPU_BUILD_DIR "$ENV{LITENPU_BUILD_DIR}")
    else()
        set(LITENPU_BUILD_DIR "${LITENPU_REPO_ROOT}/build")
    endif()
endif()
if(NOT IS_ABSOLUTE "${LITENPU_BUILD_DIR}")
    get_filename_component(LITENPU_BUILD_DIR "${LITENPU_REPO_ROOT}/${LITENPU_BUILD_DIR}" ABSOLUTE)
endif()

if(NOT DEFINED LLAMA_CPP_DIR)
    if(DEFINED ENV{LLAMA_CPP_DIR} AND NOT "$ENV{LLAMA_CPP_DIR}" STREQUAL "")
        set(LLAMA_CPP_DIR "$ENV{LLAMA_CPP_DIR}")
    else()
        set(LLAMA_CPP_DIR "${LITENPU_BUILD_DIR}/llama.cpp")
    endif()
endif()
if(NOT IS_ABSOLUTE "${LLAMA_CPP_DIR}")
    get_filename_component(LLAMA_CPP_DIR "${LITENPU_REPO_ROOT}/${LLAMA_CPP_DIR}" ABSOLUTE)
endif()

if(NOT DEFINED LITENPU_DRIVER_DIR)
    set(LITENPU_DRIVER_DIR "${LITENPU_BUILD_DIR}/driver_prod")
endif()
if(NOT IS_ABSOLUTE "${LITENPU_DRIVER_DIR}")
    get_filename_component(LITENPU_DRIVER_DIR "${LITENPU_REPO_ROOT}/${LITENPU_DRIVER_DIR}" ABSOLUTE)
endif()

if(NOT DEFINED LLAMA_CPP_BUILD_DIR)
    set(LLAMA_CPP_BUILD_DIR "${LLAMA_CPP_DIR}/build")
endif()
if(NOT IS_ABSOLUTE "${LLAMA_CPP_BUILD_DIR}")
    get_filename_component(LLAMA_CPP_BUILD_DIR "${LITENPU_REPO_ROOT}/${LLAMA_CPP_BUILD_DIR}" ABSOLUTE)
endif()

find_library(LITENPU_LIB
    NAMES litenpu
    HINTS "${LITENPU_DRIVER_DIR}"
    NO_DEFAULT_PATH
    REQUIRED
)

find_library(GGML_BASE_LIB
    NAMES ggml-base
    HINTS "${LLAMA_CPP_BUILD_DIR}/bin" "${LLAMA_CPP_BUILD_DIR}/ggml/src"
    NO_DEFAULT_PATH
)

add_library(ggml-litenpu SHARED
    "${CMAKE_CURRENT_SOURCE_DIR}/ggml_litenpu.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ggml_litenpu_buffer.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ggml_litenpu_plan_cache.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ggml_litenpu_moe.cpp"
    "${LITENPU_REPO_ROOT}/adapters/common/litenpu_w4_repack.c"
    "${LITENPU_REPO_ROOT}/adapters/common/litenpu_moe_cache.c"
)

target_compile_definitions(ggml-litenpu PRIVATE
    GGML_BACKEND_DL
    GGML_BACKEND_SHARED
    GGML_BACKEND_BUILD
)

target_include_directories(ggml-litenpu PRIVATE
    "${LITENPU_REPO_ROOT}/driver/include"
    "${LITENPU_REPO_ROOT}/adapters/common"
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${LLAMA_CPP_DIR}/ggml/include"
    "${LLAMA_CPP_DIR}/ggml/src"
)

if(NOT DEFINED LITENPU_GGML_SIMD_FLAGS)
    if(DEFINED ENV{LITENPU_GGML_SIMD_FLAGS})
        set(LITENPU_GGML_SIMD_FLAGS "$ENV{LITENPU_GGML_SIMD_FLAGS}")
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
        set(LITENPU_GGML_SIMD_FLAGS "-mavx2 -mfma -mf16c")
    else()
        set(LITENPU_GGML_SIMD_FLAGS "")
    endif()
endif()
separate_arguments(_LITENPU_GGML_SIMD_LIST NATIVE_COMMAND "${LITENPU_GGML_SIMD_FLAGS}")

target_compile_options(ggml-litenpu PRIVATE -O3 -Wall -Wextra -Werror ${_LITENPU_GGML_SIMD_LIST})

set_target_properties(ggml-litenpu PROPERTIES
    OUTPUT_NAME "ggml-litenpu"
    PREFIX "lib"
    BUILD_WITH_INSTALL_RPATH TRUE
    INSTALL_RPATH "\$ORIGIN"
)

target_link_libraries(ggml-litenpu PRIVATE "${LITENPU_LIB}" pthread m)
if(GGML_BASE_LIB)
    target_link_libraries(ggml-litenpu PRIVATE "${GGML_BASE_LIB}")
endif()
