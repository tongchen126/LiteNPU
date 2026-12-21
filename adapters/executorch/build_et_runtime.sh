#!/usr/bin/env bash
#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
# Build ExecuTorch C++17 runtime, portable selective CPU ops, `liblitenpu_et.a`,
# and `et_runner` / `et_runner_rv32` for `x86_64` or pure `rv32ima` (no RVC).

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"

if [[ -f "${REPO_ROOT}/env.sh" ]]; then
    # shellcheck disable=SC1091
    source "${REPO_ROOT}/env.sh"
fi

BUILD_BASE="${LITENPU_BUILD_DIR:-build}"
if [[ "${BUILD_BASE}" != /* ]]; then
    BUILD_BASE="${REPO_ROOT}/${BUILD_BASE}"
fi

ARCH="x86_64"
EXECUTORCH_SRC="${BUILD_BASE}/executorch_src"
DRIVER_DIR=""
OUTPUT_DIR=""
RV32_CACHE_DIR="${BUILD_BASE}/riscv_linux_cache"
PYTHON_BIN=""
FLATC_BIN=""
SELECT_OPS="aten::tanh.out,aten::sigmoid.out,aten::elu.out,aten::gelu.out,aten::leaky_relu.out,aten::hardtanh.out,aten::clamp.out,aten::relu.out,aten::add.out,aten::mul.out,aten::sub.out,aten::div.out,aten::pow.Tensor_Scalar_out,aten::sqrt.out,aten::rsqrt.out,aten::exp.out,aten::_softmax.out,aten::native_layer_norm.out,aten::cat.out"
JOBS="$(nproc 2>/dev/null || echo 4)"

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]
  --executorch-src <dir>   ExecuTorch source tree (default: ${EXECUTORCH_SRC})
  --arch <x86_64|rv32ima>  Target architecture (default: ${ARCH})
  --driver-dir <dir>       Built LiteNPU driver directory containing liblitenpu.a
  --output-dir <dir>       Output directory (default: ${BUILD_BASE}/et_<arch>)
  --rv32-cache-dir <dir>   RV32IMA musl sysroot/cache dir (default: ${RV32_CACHE_DIR})
  --python <path>          Python executable with pyyaml (default: et_venv or python3)
  --flatc <path>           Optional prebuilt host flatc executable
  --select-ops <ops>       Comma-separated ATen ops or 'all' (default: common CPU fallback ops)
  -j, --jobs <N>           Parallel build jobs (default: ${JOBS})
  -h, --help               Show this help
EOF
}

require_arg() {
    if [[ "$1" -lt 2 ]]; then
        echo "Error: $2 requires an argument." >&2
        exit 2
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --executorch-src) require_arg "$#" "$1"; EXECUTORCH_SRC="$2"; shift 2 ;;
        --arch)           require_arg "$#" "$1"; ARCH="$2"; shift 2 ;;
        --driver-dir)     require_arg "$#" "$1"; DRIVER_DIR="$2"; shift 2 ;;
        --output-dir)     require_arg "$#" "$1"; OUTPUT_DIR="$2"; shift 2 ;;
        --rv32-cache-dir) require_arg "$#" "$1"; RV32_CACHE_DIR="$2"; shift 2 ;;
        --python)         require_arg "$#" "$1"; PYTHON_BIN="$2"; shift 2 ;;
        --flatc)          require_arg "$#" "$1"; FLATC_BIN="$2"; shift 2 ;;
        --select-ops)     require_arg "$#" "$1"; SELECT_OPS="$2"; shift 2 ;;
        -j|--jobs)        require_arg "$#" "$1"; JOBS="$2"; shift 2 ;;
        -h|--help)        usage; exit 0 ;;
        *)                echo "Unknown argument: $1" >&2; usage; exit 2 ;;
    esac
done

case "${ARCH}" in
    x86_64|rv32ima) ;;
    *) echo "Unsupported --arch '${ARCH}' (expected x86_64 or rv32ima)." >&2; exit 2 ;;
esac

if [[ "${EXECUTORCH_SRC}" != /* ]]; then
    EXECUTORCH_SRC="${REPO_ROOT}/${EXECUTORCH_SRC}"
fi
EXECUTORCH_SRC="$(cd -- "${EXECUTORCH_SRC}" && pwd)"

if [[ -z "${DRIVER_DIR}" ]]; then
    if [[ "${ARCH}" == "x86_64" ]]; then
        DRIVER_DIR="${BUILD_BASE}/driver"
    else
        DRIVER_DIR="${BUILD_BASE}/driver_rv32"
    fi
elif [[ "${DRIVER_DIR}" != /* ]]; then
    DRIVER_DIR="${REPO_ROOT}/${DRIVER_DIR}"
fi
DRIVER_DIR="$(cd -- "${DRIVER_DIR}" && pwd)"

if [[ -z "${OUTPUT_DIR}" ]]; then
    OUTPUT_DIR="${BUILD_BASE}/et_${ARCH}"
elif [[ "${OUTPUT_DIR}" != /* ]]; then
    OUTPUT_DIR="${REPO_ROOT}/${OUTPUT_DIR}"
fi
mkdir -p "${OUTPUT_DIR}"
OUTPUT_DIR="$(cd -- "${OUTPUT_DIR}" && pwd)"

if [[ "${RV32_CACHE_DIR}" != /* ]]; then
    RV32_CACHE_DIR="${REPO_ROOT}/${RV32_CACHE_DIR}"
fi

if [[ -z "${PYTHON_BIN}" ]]; then
    if [[ -e "${BUILD_BASE}/et_venv/bin/python" ]] && "${BUILD_BASE}/et_venv/bin/python" -c "import yaml" >/dev/null 2>&1; then
        PYTHON_BIN="${BUILD_BASE}/et_venv/bin/python"
    else
        PYTHON_BIN="$(command -v python3)"
    fi
fi

if ! "${PYTHON_BIN}" -c "import yaml" >/dev/null 2>&1; then
    echo "Python executable '${PYTHON_BIN}' lacks PyYAML (pass --python <et_venv/bin/python>)." >&2
    exit 1
fi

[[ -f "${DRIVER_DIR}/liblitenpu.a" ]] || {
    echo "Missing ${DRIVER_DIR}/liblitenpu.a — build LiteNPU driver first." >&2
    exit 1
}

# ExecuTorch's root CMakeLists.txt requires the source directory basename to be `executorch`.
SRC_LINK_PARENT="${OUTPUT_DIR}/_et_src_link"
mkdir -p "${SRC_LINK_PARENT}"
ET_CMAKE_SRC="${SRC_LINK_PARENT}/executorch"
ln -sfn "${EXECUTORCH_SRC}" "${ET_CMAKE_SRC}"

CMAKE_BUILD_DIR="${OUTPUT_DIR}/cmake_build"
mkdir -p "${CMAKE_BUILD_DIR}"

if [[ -z "${FLATC_BIN}" ]]; then
    for cand in \
        "${BUILD_BASE}/et_x86_64/cmake_build/third-party/flatc_ep/src/flatbuffers_ep-build/flatc" \
        "${BUILD_BASE}/et_x86_64/cmake_build/third-party/flatc_ep/bin/flatc" \
        "${CMAKE_BUILD_DIR}/third-party/flatc_ep/bin/flatc"; do
        if [[ -x "${cand}" ]]; then
            FLATC_BIN="${cand}"
            break
        fi
    done
fi

CMAKE_ARGS=(
    -S "${ET_CMAKE_SRC}"
    -B "${CMAKE_BUILD_DIR}"
    -DCMAKE_BUILD_TYPE=Release
    -DPYTHON_EXECUTABLE="${PYTHON_BIN}"
    -DEXECUTORCH_BUILD_EXECUTOR_RUNNER=OFF
    -DEXECUTORCH_BUILD_EXTENSION_DATA_LOADER=ON
    -DEXECUTORCH_BUILD_EXTENSION_FLAT_TENSOR=OFF
    -DEXECUTORCH_BUILD_EXTENSION_EVALUE_UTIL=OFF
    -DEXECUTORCH_BUILD_EXTENSION_RUNNER_UTIL=OFF
    -DEXECUTORCH_BUILD_PORTABLE_OPS=ON
    -DEXECUTORCH_BUILD_KERNELS_QUANTIZED=ON
    -DEXECUTORCH_BUILD_PTHREADPOOL=OFF
    -DEXECUTORCH_BUILD_CPUINFO=OFF
    -DEXECUTORCH_BUILD_XNNPACK=OFF
    -DEXECUTORCH_BUILD_DEVTOOLS=OFF
    -DEXECUTORCH_BUILD_TESTS=OFF
    -DEXECUTORCH_ENABLE_EVENT_TRACER=OFF
    -DEXECUTORCH_ENABLE_BUNDLE_IO=OFF
    -DEXECUTORCH_ENABLE_LOGGING=OFF
    -DEXECUTORCH_ENABLE_PROGRAM_VERIFICATION=OFF
    -DEXECUTORCH_OPTIMIZE_SIZE=ON
    -DEXECUTORCH_USE_DL=OFF
)

if [[ -n "${SELECT_OPS}" && "${SELECT_OPS}" != "all" ]]; then
    # Pin MAX_KERNEL_NUM so quantized_ops_lib registrations do not overflow
    # gen_selected_max_kernel_num's selective portable-only table size.
    CMAKE_ARGS+=("-DEXECUTORCH_SELECT_OPS_LIST=${SELECT_OPS}" "-DMAX_KERNEL_NUM=256")
    OPS_TARGET="executorch_selected_kernels"
else
    OPS_TARGET="portable_ops_lib"
fi

if [[ -n "${FLATC_BIN}" && -x "${FLATC_BIN}" ]]; then
    CMAKE_ARGS+=("-DFLATC_EXECUTABLE=${FLATC_BIN}")
fi

ET_INC_FLAGS=(
    -isystem "${SRC_LINK_PARENT}"
    -isystem "${ET_CMAKE_SRC}/runtime/core/portable_type/c10"
    -isystem "${CMAKE_BUILD_DIR}/include"
)
ADAPTER_CXXFLAGS_COMMON=(
    -std=c++17
    -O2
    -fno-exceptions
    -fno-rtti
    -DEXECUTORCH_HEADER_AVAILABLE
    -DC10_USING_CUSTOM_GENERATED_MACROS
    -DET_LOG_ENABLED=0
    -Wall
    -Wextra
    -Werror
    "-I${REPO_ROOT}/driver/include"
    "-I${SCRIPT_DIR}"
    "-I${SCRIPT_DIR}/../common"
)

if [[ "${ARCH}" == "x86_64" ]]; then
    CXX_BIN="${CXX:-$(command -v g++)}"
    AR_BIN="${AR:-$(command -v ar)}"

    CMAKE_ARGS+=(
        "-DCMAKE_C_FLAGS=-I${SRC_LINK_PARENT}"
        "-DCMAKE_CXX_FLAGS=-I${SRC_LINK_PARENT}"
    )
    cmake "${CMAKE_ARGS[@]}"
    cmake --build "${CMAKE_BUILD_DIR}" -j"${JOBS}" \
        --target executorch_core executorch extension_data_loader "${OPS_TARGET}" quantized_ops_lib

    "${CXX_BIN}" "${ADAPTER_CXXFLAGS_COMMON[@]}" -fPIC "${ET_INC_FLAGS[@]}" \
        -c "${SCRIPT_DIR}/litenpu_et_backend.cpp" \
        -o "${OUTPUT_DIR}/litenpu_et_backend.o"
    "${AR_BIN}" rcs "${OUTPUT_DIR}/liblitenpu_et.a" "${OUTPUT_DIR}/litenpu_et_backend.o"

    "${CXX_BIN}" "${ADAPTER_CXXFLAGS_COMMON[@]}" "${ET_INC_FLAGS[@]}" \
        -c "${SCRIPT_DIR}/et_runner.cpp" \
        -o "${OUTPUT_DIR}/et_runner.o"

    "${CXX_BIN}" -O2 -Wl,--gc-sections \
        "${OUTPUT_DIR}/et_runner.o" \
        "${OUTPUT_DIR}/liblitenpu_et.a" \
        -Wl,--whole-archive \
            "${CMAKE_BUILD_DIR}/lib${OPS_TARGET}.a" \
            "${CMAKE_BUILD_DIR}/kernels/quantized/libquantized_ops_lib.a" \
            "${CMAKE_BUILD_DIR}/libexecutorch.a" \
            "${DRIVER_DIR}/liblitenpu.a" \
        -Wl,--no-whole-archive \
        "${CMAKE_BUILD_DIR}/kernels/quantized/libquantized_kernels.a" \
        "${CMAKE_BUILD_DIR}/kernels/portable/libportable_kernels.a" \
        "${CMAKE_BUILD_DIR}/kernels/portable/cpu/util/libkernels_util_all_deps.a" \
        "${CMAKE_BUILD_DIR}/extension/data_loader/libextension_data_loader.a" \
        "${CMAKE_BUILD_DIR}/libexecutorch_core.a" \
        -pthread -lm \
        -o "${OUTPUT_DIR}/et_runner"

    echo "[build_et_runtime] Built x86_64 ExecuTorch artifacts in ${OUTPUT_DIR}:"
    ls -lh "${OUTPUT_DIR}/liblitenpu_et.a" "${OUTPUT_DIR}/et_runner"
else
    if ! command -v riscv32-amd-linux-gnu-g++ >/dev/null 2>&1; then
        declare -F litenpu_source_vivado >/dev/null && litenpu_source_vivado || true
    fi
    RV32_CXX="$(command -v riscv32-amd-linux-gnu-g++ || true)"
    RV32_CC_RAW="$(command -v riscv32-amd-linux-gnu-gcc || true)"
    [[ -n "${RV32_CXX}" && -n "${RV32_CC_RAW}" ]] || {
        echo "riscv32-amd-linux-gnu-g++ not found (check env.sh / LITEX_ENV_VIVADO)." >&2
        exit 1
    }

    RV32_SYSROOT="${RV32_CACHE_DIR}/sysroot"
    RV32_SPECS="${RV32_SYSROOT}/lib/musl-rv32ima.specs"
    [[ -f "${RV32_SPECS}" ]] || {
        echo "Missing ${RV32_SPECS}; build RV32IMA musl sysroot first." >&2
        exit 1
    }

    BAREMETAL_CC="$(command -v riscv64-unknown-elf-gcc || true)"
    [[ -n "${BAREMETAL_CC}" ]] || {
        echo "riscv64-unknown-elf-gcc not found (needed for pure rv32ia libgcc.a)." >&2
        exit 1
    }
    PURE_LIBGCC="$("${BAREMETAL_CC}" -march=rv32ima -mabi=ilp32 -print-libgcc-file-name)"
    if [[ ! -f "${PURE_LIBGCC}" ]]; then
        PURE_LIBGCC="$("${BAREMETAL_CC}" -march=rv32ia -mabi=ilp32 -print-libgcc-file-name)"
    fi
    [[ -f "${PURE_LIBGCC}" ]] || {
        echo "Pure rv32ia/ilp32 libgcc.a not found." >&2
        exit 1
    }

    RV32_AR="${RV32_CACHE_DIR}/bin/rv32ima-linux-musl-ar"
    RV32_CC="${RV32_CACHE_DIR}/bin/rv32ima-linux-musl-gcc"
    [[ -x "${RV32_AR}" && -x "${RV32_CC}" ]] || {
        echo "Missing ${RV32_AR} or ${RV32_CC}." >&2
        exit 1
    }

    # Discover C++ standard library include paths dynamically from the cross-compiler.
    mapfile -t _cpp_inc_list < <(
        "${RV32_CXX}" -E -x c++ -v /dev/null -o /dev/null 2>&1 \
        | awk '/#include <...> search starts here:/{flag=1;next}/End of search list./{flag=0}flag{print $1}' \
        | grep '/c++/'
    )
    [[ ${#_cpp_inc_list[@]} -gt 0 ]] || {
        echo "Failed to discover C++ include directories from ${RV32_CXX}." >&2
        exit 1
    }

    CXX_COMPAT_DIR="${OUTPUT_DIR}/cxx_compat"
    mkdir -p "${CXX_COMPAT_DIR}/bits" "${CXX_COMPAT_DIR}/c10_compat/torch/headeronly/macros"
    cat > "${CXX_COMPAT_DIR}/bits/c++config.h" <<'EOF'
#ifndef _LITENPU_RV32_CXXCONFIG_WRAP
#define _LITENPU_RV32_CXXCONFIG_WRAP 1
#include_next <bits/c++config.h>
#undef _GLIBCXX_EXTERN_TEMPLATE
#define _GLIBCXX_EXTERN_TEMPLATE 0
#endif
EOF

    cat > "${CXX_COMPAT_DIR}/bits/ctype_base.h" <<'EOF'
namespace std _GLIBCXX_VISIBILITY(default)
{
_GLIBCXX_BEGIN_NAMESPACE_VERSION
  struct ctype_base
  {
    typedef const int* __to_type;
    typedef unsigned short mask;
    static const mask upper  = (1u << 0);
    static const mask lower  = (1u << 1);
    static const mask alpha  = (1u << 2);
    static const mask digit  = (1u << 3);
    static const mask xdigit = (1u << 4);
    static const mask space  = (1u << 5);
    static const mask print  = (1u << 6);
    static const mask graph  = (1u << 2) | (1u << 3) | (1u << 8);
    static const mask cntrl  = (1u << 7);
    static const mask punct  = (1u << 8);
    static const mask alnum  = (1u << 2) | (1u << 3);
#if __cplusplus >= 201103L
    static const mask blank  = (1u << 9);
#endif
  };
_GLIBCXX_END_NAMESPACE_VERSION
}
EOF

    cat > "${CXX_COMPAT_DIR}/assert.h" <<'EOF'
#include <features.h>

#undef assert

#ifdef NDEBUG
#define assert(x) (void)0
#else
#define assert(x) ((void)((x) || (__assert_fail(#x, __FILE__, __LINE__, __func__),0)))
#endif

#if __STDC_VERSION__ >= 201112L && !defined(__cplusplus)
#define static_assert _Static_assert
#endif

#ifndef _LITENPU_ASSERT_FAIL_DECLARED
#define _LITENPU_ASSERT_FAIL_DECLARED 1
#ifdef __cplusplus
extern "C" {
#endif
_Noreturn void __assert_fail (const char *, const char *, int, const char *);
#ifdef __cplusplus
}
#endif
#endif
EOF

    cat > "${CXX_COMPAT_DIR}/c10_compat/torch/headeronly/macros/Macros.h" <<'EOF'
#ifndef _LITENPU_RV32_MACROS_WRAP
#define _LITENPU_RV32_MACROS_WRAP 1
#include <cassert>
#define __assert_fail __c10_unused_glibc_assert_fail
#include_next <torch/headeronly/macros/Macros.h>
#undef __assert_fail
#endif
EOF

    RV32_CXX_WRAP="${OUTPUT_DIR}/rv32ima-linux-musl-g++"
    {
        echo '#!/usr/bin/env sh'
        printf 'exec "%s" -specs "%s" --sysroot="%s" -nostdinc++ -I"%s" -isystem "%s" ' \
            "${RV32_CXX}" "${RV32_SPECS}" "${RV32_SYSROOT}" "${CXX_COMPAT_DIR}/c10_compat" "${CXX_COMPAT_DIR}"
        for inc_d in "${_cpp_inc_list[@]}"; do
            printf -- '-isystem "%s" ' "${inc_d}"
        done
        printf -- '-D"__GLIBC_PREREQ(maj,min)=0" -D__locale_t=locale_t '
        printf -- '-march=rv32ima -mabi=ilp32 -mno-relax "$@"\n'
    } > "${RV32_CXX_WRAP}"
    chmod +x "${RV32_CXX_WRAP}"

    TOOLCHAIN_CMAKE="${OUTPUT_DIR}/rv32ima_toolchain.cmake"
    cat > "${TOOLCHAIN_CMAKE}" <<EOF
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR riscv32)
set(CMAKE_SYSROOT "${RV32_SYSROOT}")
set(CMAKE_C_COMPILER "${RV32_CC}")
set(CMAKE_CXX_COMPILER "${RV32_CXX_WRAP}")
set(CMAKE_AR "${RV32_AR}" CACHE FILEPATH "" FORCE)
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
set(CMAKE_C_FLAGS_INIT "-march=rv32ima -mabi=ilp32 -mno-relax -I${SRC_LINK_PARENT}")
set(CMAKE_CXX_FLAGS_INIT "-march=rv32ima -mabi=ilp32 -mno-relax -fno-exceptions -fno-rtti -fno-threadsafe-statics -D_GLIBCXX_EXTERN_TEMPLATE=0 -Wno-poison-system-directories -I${SRC_LINK_PARENT}")
set(CMAKE_FIND_ROOT_PATH "${RV32_SYSROOT}")
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
EOF

    CMAKE_ARGS+=("-DCMAKE_TOOLCHAIN_FILE=${TOOLCHAIN_CMAKE}")
    # Do not pass -DCMAKE_C_FLAGS/-DCMAKE_CXX_FLAGS here so rv32ima_toolchain.cmake
    # CMAKE_*_FLAGS_INIT (-fno-threadsafe-statics, -D_GLIBCXX_EXTERN_TEMPLATE=0, etc.) stay intact.
    cmake "${CMAKE_ARGS[@]}"
    cmake --build "${CMAKE_BUILD_DIR}" -j"${JOBS}" \
        --target executorch_core executorch extension_data_loader "${OPS_TARGET}" quantized_ops_lib

    RV32_EXTRA_CXXFLAGS=(
        -ffunction-sections
        -fdata-sections
        -fno-threadsafe-statics
        -D_GLIBCXX_EXTERN_TEMPLATE=0
        -Wno-poison-system-directories
    )

    "${RV32_CXX_WRAP}" "${ADAPTER_CXXFLAGS_COMMON[@]}" "${RV32_EXTRA_CXXFLAGS[@]}" -fPIC "${ET_INC_FLAGS[@]}" \
        -c "${SCRIPT_DIR}/litenpu_et_backend.cpp" \
        -o "${OUTPUT_DIR}/litenpu_et_backend.o"
    "${RV32_AR}" rcs "${OUTPUT_DIR}/liblitenpu_et.a" "${OUTPUT_DIR}/litenpu_et_backend.o"

    "${RV32_CXX_WRAP}" "${ADAPTER_CXXFLAGS_COMMON[@]}" "${RV32_EXTRA_CXXFLAGS[@]}" "${ET_INC_FLAGS[@]}" \
        -c "${SCRIPT_DIR}/rv32_cxx_abi.cpp" \
        -o "${OUTPUT_DIR}/rv32_cxx_abi.o"

    "${RV32_CXX_WRAP}" "${ADAPTER_CXXFLAGS_COMMON[@]}" "${RV32_EXTRA_CXXFLAGS[@]}" "${ET_INC_FLAGS[@]}" \
        -c "${SCRIPT_DIR}/et_runner.cpp" \
        -o "${OUTPUT_DIR}/et_runner.o"

    "${RV32_CXX_WRAP}" -O2 -Wl,--gc-sections \
        "${OUTPUT_DIR}/et_runner.o" \
        "${OUTPUT_DIR}/rv32_cxx_abi.o" \
        "${OUTPUT_DIR}/liblitenpu_et.a" \
        -Wl,--whole-archive \
            "${CMAKE_BUILD_DIR}/lib${OPS_TARGET}.a" \
            "${CMAKE_BUILD_DIR}/kernels/quantized/libquantized_ops_lib.a" \
            "${CMAKE_BUILD_DIR}/libexecutorch.a" \
            "${DRIVER_DIR}/liblitenpu.a" \
        -Wl,--no-whole-archive \
        "${CMAKE_BUILD_DIR}/kernels/quantized/libquantized_kernels.a" \
        "${CMAKE_BUILD_DIR}/kernels/portable/libportable_kernels.a" \
        "${CMAKE_BUILD_DIR}/kernels/portable/cpu/util/libkernels_util_all_deps.a" \
        "${CMAKE_BUILD_DIR}/extension/data_loader/libextension_data_loader.a" \
        "${CMAKE_BUILD_DIR}/libexecutorch_core.a" \
        -nodefaultlibs -lm -lc "${PURE_LIBGCC}" \
        -o "${OUTPUT_DIR}/et_runner_rv32"

    echo "[build_et_runtime] Built rv32ima ExecuTorch artifacts in ${OUTPUT_DIR}:"
    ls -lh "${OUTPUT_DIR}/liblitenpu_et.a" "${OUTPUT_DIR}/et_runner_rv32"
fi
