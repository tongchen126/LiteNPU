#!/usr/bin/env bash
#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
# Host PCIe x86/ARM64 Linux FPGA accelerator build script:
#   - Elaborates/synthesizes any LiteX PCIe `--target` (or `--reuse-soc-dir`)
#   - Builds `liblitenpu.{so,a}`, `liblitenpu_ort.so`, `liblitenpu_ort_ep.so`,
#     `liblitenpu_et.a`, `ort_plugin_runner_c`, `litenpu_diag`, `litenpu_demo`,
#     `litenpu_post`, `litenpu_monitor`, and optional `litenpu_npu.ko` via
#     `deploy/pcie_linux/Makefile`, `driver/Makefile`, and
#     `adapters/onnxruntime/Makefile`
#   - Stages capability-filtered POST packages (`post/`) and ONNX/representative
#     model bundle (`models/`) into `<OUT_DIR>`
#

set -euo pipefail

# Normalize architecture spellings so `uname -m` and compiler triples compare equal.
normalize_arch() {
    case "$1" in
        arm64|aarch64*) echo "aarch64" ;;
        amd64|x86_64|x86-64) echo "x86_64" ;;
        i[3-6]86) echo "i386" ;;
        *) echo "$1" ;;
    esac
}

# Decide how to treat the kernel module from the *compiler* target (not just CROSS_CC), because
# `CC=<cross-gcc>` is also honoured and a host-arch litenpu_npu.ko must never be staged next to a
# cross-built userspace. Prints one of:
#   native      compiler targets the build host: build against KDIR (default: running kernel headers)
#   cross-build cross compiler with an explicit cross-kernel setup (KDIR and ARCH/CROSS_COMPILE)
#   cross-skip  cross compiler without a cross-kernel setup: skip the module
kmod_build_decision() {
    local cc="$1" cc_arch host_arch
    cc_arch="$("${cc}" -dumpmachine 2>/dev/null | cut -d- -f1 || true)"
    if [[ -z "${cc_arch}" ]]; then
        # Target undeterminable: keep the historical rule (explicit CROSS_CC implies cross build).
        if [[ -n "${CROSS_CC:-}" ]]; then
            cc_arch="unknown"
        else
            echo "native"
            return 0
        fi
    fi
    host_arch="$(normalize_arch "$(uname -m)")"
    if [[ "$(normalize_arch "${cc_arch}")" == "${host_arch}" ]]; then
        echo "native"
    elif [[ -n "${KDIR:-}" && ( -n "${ARCH:-}" || -n "${CROSS_COMPILE:-}" ) ]]; then
        echo "cross-build"
    else
        echo "cross-skip"
    fi
}

# Sourcing this file (tests) only defines the helpers above.
if [[ "${BASH_SOURCE[0]}" != "${0}" ]]; then
    return 0
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
if [[ -f "${REPO_ROOT}/env.sh" ]]; then
    # shellcheck disable=SC1091
    source "${REPO_ROOT}/env.sh"
fi

_RAW_BUILD_DIR="${LITENPU_BUILD_DIR:-build}"
if [[ "${_RAW_BUILD_DIR}" == /* ]]; then
    DEFAULT_OUT_DIR="${_RAW_BUILD_DIR}/demo_pcie_linux"
else
    DEFAULT_OUT_DIR="${REPO_ROOT}/${_RAW_BUILD_DIR}/demo_pcie_linux"
fi
OUT_DIR="${OUTPUT_DIR:-${DEFAULT_OUT_DIR}}"

TARGET_PY=""
REUSE_SOC_DIR=""
ONNX_PATH=""
SAMPLES_N="4"
HAS_CSR_CSV=0
HAS_CSR_JSON=0
CUSTOM_CSR_CSV=""
CUSTOM_CSR_JSON=""
WANT_GATEWARE=1
SKIP_HOST_SW=0
SKIP_KMOD=0
SKIP_PACKAGES=0
WITH_LEGACY_POST=0
EXTRA_ARGS=()

usage() {
    cat <<EOF
Usage: $(basename "$0") --target <PATH> [OPTIONS...] [EXTRA_TARGET_ARGS...]
       $(basename "$0") --reuse-soc-dir <DIR> [OPTIONS...]

Build a LiteNPU PCIe Linux FPGA accelerator bundle (csr.csv, soc.json, optional
fpga.bit/fpga.bin, liblitenpu.{so,a}, liblitenpu_ort.so, liblitenpu_ort_ep.so,
liblitenpu_et.a, ort_plugin_runner_c, litenpu_diag, litenpu_demo, litenpu_post,
litenpu_monitor, optional litenpu_npu.ko, and staged post/ + models/ packages)
into <OUT_DIR>.

Board-Swapping & Target Selection:
  --target <PATH>              LiteX PCIe SoC target Python script
                               (REQUIRED unless --reuse-soc-dir is specified).
                               Example: --target targets/xc7k70t_litenpu_pcie.py
  --reuse-soc-dir <DIR>        Skip target elaboration/synthesis and reuse an
                               existing LiteX PCIe build directory (copies
                               csr.csv, soc.json, fpga.bit/fpga.bin if present,
                               then builds the PCIe Linux software/package bundle).
  --output-dir <DIR>           Build output directory
                               (default: ${DEFAULT_OUT_DIR}, or \$OUTPUT_DIR).
  --no-compile-gateware        Elaborate PCIe SoC Verilog + csr.csv + soc.json
                               only; skip Vivado bitstream synthesis/PnR.
  --no-compile                 Alias for --no-compile-gateware.
  --skip-host-build            Skip building driver, apps, kmod, and packages.
  --skip-kmod                  Skip building kernel module litenpu_npu.ko.
  --skip-packages              Skip generating post/ and models/ packages.
  --with-legacy-post           Also build legacy static demo_post binary (defaults
                               to \`--uri npu://\`; use an opt-in mock library build
                               for \`--uri mock://\`).

Model & Package Options:
  --onnx <PATH>                Optional quantized .onnx or precompiled .pkg.bin
                               to stage into <OUT_DIR>/models/model.pkg.bin
                               (default: auto-builds hardware-matched QDQ ONNX).
  --samples <N>                Number of golden samples in samples.bin (default: 4).

LiteNPU Hardware Architecture Flags (forwarded to <TARGET_PY> --build):
  --features <EXPR>            HWFeature capability bitmask preset or expression
                               (default: CNN). Choices: CORE_BASE, CNN, SEQ_TF,
                               VIT, CNN+LOWBIT, FULL. Controls which optional
                               hardware sub-engines (Pointwise, Spatial2D,
                               Transformer, W4A8 LowBit) are synthesized vs LUT/
                               DSP/BRAM area.
  --num-cores <N>              Parallel TileEngine core instances 1..8 (default: 1
                               when supported by target). Scales DSP/BRAM/LUT
                               linearly and enables CommandRing v2 parallelism.
  --tile-m <M>                 Output-stationary M tile height in rows (default: 16).
                               Scales accumulator/output staging BRAM & LUT.
  --tile-n <N>                 Output-stationary N tile width in channels (default: 16).
                               Must be a multiple of --lanes-n; scales accumulators.
  --tile-k <K>                 Reduction K sub-tile depth (default: 16).
                               Must be a multiple of --simd-k; scales staging BRAM.
  --simd-k <K>                 SIMD INT8 dot-product width per PE lane (default: 8).
                               Peak MACs/cycle = SIMD_K x LANES_N; scales DSP48/LUT.
  --lanes-n <N>                Parallel output-channel PE lanes (default: 8).
                               Peak MACs/cycle = SIMD_K x LANES_N; scales DSP48/LUT.
  --onchip-arena-kb <KB>       Per-core synchronous BRAM activation scratchpad in
                               KiB (AddrSpaceID=7, default: 64, 0 disables).
                               Trades BRAM36 blocks for DDR2 VRAM bandwidth.
  --norm-max-row-bytes <BYTES> NormReduceEngine max row buffer width in bytes for
                               LayerNorm/RMSNorm/Softmax (default: 4096).
                               Affects BRAM allocation when TRANSFORMER is enabled.
  --npu-clk-freq <HZ>          Async TileEngine clock frequency in Hz (default:
                               125000000.0 on xc7k70t_litenpu_pcie.py; 0 = sync).
                               Decouples NPU Fmax from PCIe/sys_clk via CDC.
  --sys-clk-freq <HZ>          SoC system/DDR2/AXI clock frequency in Hz
                               (default: 100e6). Affects DDR2/PCIe bridge timing.
  -h, --help                   Show this help message and exit.

Software Build Environment Variables:
  CROSS_CC / CC                C compiler for driver and apps (default:
                               \${CC:-gcc}; e.g. CROSS_CC=aarch64-linux-gnu-gcc).
  CROSS_AR / AR                Archiver tool (default: derived or \${AR:-ar}).
  CROSS_CXX / CXX              C++ compiler for liblitenpu_et.a (default: derived
                               from CROSS_CC or \${CXX:-g++}).
  ORT_INCLUDE_DIR              ONNX Runtime SDK include dir for liblitenpu_ort_ep.so
                               (default: auto-detected from pkg-config/env.sh).
  ORT_LIB_DIR                  ONNX Runtime SDK lib dir (default: auto-detected).
  KDIR                         Kernel headers/build dir for kmod (default:
                               /lib/modules/\$(uname -r)/build).
  ARCH / CROSS_COMPILE         Kernel cross-build settings. When the C compiler
                               (CROSS_CC / CC) does not target this host, the kernel
                               module is built only if KDIR and (ARCH or CROSS_COMPILE)
                               are set; otherwise it is skipped (never host-arch).
  LITENPU_ENABLE_MOCK_BACKEND  Set to 1 to build the opt-in host/test mock backend
                               (\`mock://\`) into liblitenpu.{a,so} and legacy
                               demo_post; default 0 builds the production library
                               exposing only \`npu://\`.

Examples:
  $(basename "$0") --target targets/xc7k70t_litenpu_pcie.py --features CNN --no-compile-gateware
  $(basename "$0") --reuse-soc-dir build/pcie_prod_cnn_125m --output-dir build/demo_pcie_linux
EOF
}

require_arg() {
    if [[ "$1" -lt 2 ]]; then
        echo "Error: $2 requires an argument." >&2
        exit 1
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        --target)
            require_arg "$#" "$1"
            TARGET_PY="$2"
            shift 2
            ;;
        --target=*)
            TARGET_PY="${1#*=}"
            shift
            ;;
        --reuse-soc-dir)
            require_arg "$#" "$1"
            REUSE_SOC_DIR="$2"
            shift 2
            ;;
        --reuse-soc-dir=*)
            REUSE_SOC_DIR="${1#*=}"
            shift
            ;;
        --output-dir)
            require_arg "$#" "$1"
            OUT_DIR="$2"
            shift 2
            ;;
        --output-dir=*)
            OUT_DIR="${1#*=}"
            shift
            ;;
        --onnx)
            require_arg "$#" "$1"
            ONNX_PATH="$2"
            shift 2
            ;;
        --onnx=*)
            ONNX_PATH="${1#*=}"
            shift
            ;;
        --samples)
            require_arg "$#" "$1"
            SAMPLES_N="$2"
            shift 2
            ;;
        --samples=*)
            SAMPLES_N="${1#*=}"
            shift
            ;;
        --features|--num-cores|--tile-m|--tile-n|--tile-k|--simd-k|--lanes-n|\
        --onchip-arena-kb|--norm-max-row-bytes|--npu-clk-freq|--sys-clk-freq)
            require_arg "$#" "$1"
            EXTRA_ARGS+=("$1" "$2")
            shift 2
            ;;
        --features=*|--num-cores=*|--tile-m=*|--tile-n=*|--tile-k=*|--simd-k=*|--lanes-n=*|\
        --onchip-arena-kb=*|--norm-max-row-bytes=*|--npu-clk-freq=*|--sys-clk-freq=*)
            EXTRA_ARGS+=("$1")
            shift
            ;;
        --csr-csv)
            require_arg "$#" "$1"
            HAS_CSR_CSV=1
            CUSTOM_CSR_CSV="$2"
            EXTRA_ARGS+=("$1" "$2")
            shift 2
            ;;
        --csr-csv=*)
            HAS_CSR_CSV=1
            CUSTOM_CSR_CSV="${1#*=}"
            EXTRA_ARGS+=("$1")
            shift
            ;;
        --csr-json)
            require_arg "$#" "$1"
            HAS_CSR_JSON=1
            CUSTOM_CSR_JSON="$2"
            EXTRA_ARGS+=("$1" "$2")
            shift 2
            ;;
        --csr-json=*)
            HAS_CSR_JSON=1
            CUSTOM_CSR_JSON="${1#*=}"
            EXTRA_ARGS+=("$1")
            shift
            ;;
        --no-compile)
            WANT_GATEWARE=0
            EXTRA_ARGS+=("--no-compile-gateware")
            shift
            ;;
        --no-compile-gateware)
            WANT_GATEWARE=0
            EXTRA_ARGS+=("$1")
            shift
            ;;
        --skip-host-build)
            SKIP_HOST_SW=1
            shift
            ;;
        --skip-kmod)
            SKIP_KMOD=1
            shift
            ;;
        --skip-packages)
            SKIP_PACKAGES=1
            shift
            ;;
        --with-legacy-post)
            WITH_LEGACY_POST=1
            shift
            ;;
        *)
            EXTRA_ARGS+=("$1")
            shift
            ;;
    esac
done

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3)"
fi

if [[ -z "${REUSE_SOC_DIR}" ]]; then
    if [[ -z "${TARGET_PY}" ]]; then
        echo "Error: --target <path/to/target.py> is required (unless --reuse-soc-dir is specified)." >&2
        echo "Run '$(basename "$0") --help' for examples." >&2
        exit 1
    fi
    if [[ ! -f "${TARGET_PY}" ]]; then
        echo "Error: PCIe target script not found: ${TARGET_PY}" >&2
        exit 1
    fi
fi

if [[ -n "${ONNX_PATH}" && ! -f "${ONNX_PATH}" ]]; then
    echo "Error: --onnx model file not found: ${ONNX_PATH}" >&2
    exit 1
fi

mkdir -p "${OUT_DIR}"
OUT_DIR="$(cd "${OUT_DIR}" && pwd)"

copy_if_distinct() {
    local src="$1"
    local dst="$2"
    if [[ -f "${src}" ]]; then
        local src_real dst_real
        src_real="$(readlink -f "${src}")"
        dst_real="$(readlink -m "${dst}")"
        if [[ "${src_real}" != "${dst_real}" ]]; then
            cp -f "${src}" "${dst}"
        fi
        return 0
    fi
    return 1
}

build_adapters() {
    local out_dir="$1"
    local cc="$2"
    local cxx="$3"
    local ar="$4"
    local mock="$5"
    local extra_cxxflags="${6:-}"

    echo "[build.sh] Building liblitenpu_ort.so with CC=${cc}"
    make -C "${REPO_ROOT}/driver" OUT_DIR="${out_dir}" CC="${cc}" AR="${ar}" \
        LITENPU_ENABLE_MOCK_BACKEND="${mock}" \
        ORT_INCLUDE_DIR="${ORT_INCLUDE_DIR:-}" ORT_LIB_DIR="${ORT_LIB_DIR:-}" ort_plugin

    local ort_ep_api_available
    ort_ep_api_available="$(make -s --no-print-directory -C "${REPO_ROOT}/driver" \
        OUT_DIR="${out_dir}" CC="${cc}" AR="${ar}" \
        LITENPU_ENABLE_MOCK_BACKEND="${mock}" \
        ORT_INCLUDE_DIR="${ORT_INCLUDE_DIR:-}" ORT_LIB_DIR="${ORT_LIB_DIR:-}" \
        print_ort_ep_api 2>/dev/null || true)"
    if [[ "${ort_ep_api_available}" == "1" ]]; then
        echo "[build.sh] Building liblitenpu_ort_ep.so with CC=${cc}"
        make -C "${REPO_ROOT}/driver" OUT_DIR="${out_dir}" CC="${cc}" AR="${ar}" \
            LITENPU_ENABLE_MOCK_BACKEND="${mock}" \
            ORT_INCLUDE_DIR="${ORT_INCLUDE_DIR:-}" ORT_LIB_DIR="${ORT_LIB_DIR:-}" ort_plugin_ep
    else
        echo "[build.sh] Notice: ONNX Runtime >= 1.23.0 EP headers (onnxruntime_ep_c_api.h) not found; skipping liblitenpu_ort_ep.so (set ORT_INCLUDE_DIR or 'source env.sh')."
    fi

    if [[ -n "${cxx}" ]] && command -v "${cxx}" >/dev/null 2>&1; then
        echo "[build.sh] Building liblitenpu_et.a with CXX=${cxx}"
        make -C "${REPO_ROOT}/driver" OUT_DIR="${out_dir}" CC="${cc}" CXX="${cxx}" AR="${ar}" \
            LITENPU_ENABLE_MOCK_BACKEND="${mock}" EXTRA_CXXFLAGS="${extra_cxxflags}" et_backend
    else
        echo "[build.sh] Notice: C++ compiler '${cxx}' not found on PATH; skipping liblitenpu_et.a."
    fi

    echo "[build.sh] Building ort_plugin_runner_c with CC=${cc}"
    make -C "${REPO_ROOT}/adapters/onnxruntime" OUT_DIR="${out_dir}" CC="${cc}" AR="${ar}" \
        ORT_INCLUDE_DIR="${ORT_INCLUDE_DIR:-}" ORT_LIB_DIR="${ORT_LIB_DIR:-}" runner_c
}

if [[ -n "${REUSE_SOC_DIR}" ]]; then
    if [[ ! -d "${REUSE_SOC_DIR}" ]]; then
        echo "Error: --reuse-soc-dir directory does not exist: ${REUSE_SOC_DIR}" >&2
        exit 1
    fi
    REUSE_SOC_DIR="$(cd "${REUSE_SOC_DIR}" && pwd)"
    for cand in "${REUSE_SOC_DIR}/csr.csv" "${REUSE_SOC_DIR}/soc/csr.csv"; do
        copy_if_distinct "${cand}" "${OUT_DIR}/csr.csv" && break || true
    done
    for cand in "${REUSE_SOC_DIR}/soc.json" "${REUSE_SOC_DIR}/soc/soc.json"; do
        copy_if_distinct "${cand}" "${OUT_DIR}/soc.json" && break || true
    done
    BIT_CAND="$(find "${REUSE_SOC_DIR}" -maxdepth 3 -type f -name '*.bit' | sort | head -n 1 || true)"
    if [[ -n "${BIT_CAND}" && -f "${BIT_CAND}" ]]; then
        copy_if_distinct "${BIT_CAND}" "${OUT_DIR}/fpga.bit"
    fi
    BIN_CAND=""
    for bin_dir in "${REUSE_SOC_DIR}/gateware" "${REUSE_SOC_DIR}/soc/gateware"; do
        if [[ -d "${bin_dir}" ]]; then
            BIN_CAND="$(find "${bin_dir}" -maxdepth 1 -type f -name '*.bin' | sort | head -n 1 || true)"
            if [[ -n "${BIN_CAND}" ]]; then
                break
            fi
        fi
    done
    if [[ -z "${BIN_CAND}" && -f "${REUSE_SOC_DIR}/fpga.bin" ]]; then
        BIN_CAND="${REUSE_SOC_DIR}/fpga.bin"
    fi
    if [[ -n "${BIN_CAND}" && -f "${BIN_CAND}" ]]; then
        copy_if_distinct "${BIN_CAND}" "${OUT_DIR}/fpga.bin"
    fi
else
    if [[ "${WANT_GATEWARE}" -eq 1 ]] && ! command -v vivado >/dev/null 2>&1; then
        declare -F litenpu_source_vivado >/dev/null && litenpu_source_vivado
    fi

    CMD=("${PYTHON_BIN}" "${TARGET_PY}" --build --output-dir "${OUT_DIR}")
    if [[ "${HAS_CSR_CSV}" -eq 0 ]]; then
        CMD+=(--csr-csv "${OUT_DIR}/csr.csv")
    fi
    if [[ "${HAS_CSR_JSON}" -eq 0 ]]; then
        CMD+=(--csr-json "${OUT_DIR}/soc.json")
    fi
    if [[ "${#EXTRA_ARGS[@]}" -gt 0 ]]; then
        CMD+=("${EXTRA_ARGS[@]}")
    fi
    "${CMD[@]}"

    if [[ -n "${CUSTOM_CSR_CSV}" ]]; then
        if [[ -f "${CUSTOM_CSR_CSV}" ]]; then
            copy_if_distinct "${CUSTOM_CSR_CSV}" "${OUT_DIR}/csr.csv"
        elif [[ -f "${OUT_DIR}/${CUSTOM_CSR_CSV}" ]]; then
            copy_if_distinct "${OUT_DIR}/${CUSTOM_CSR_CSV}" "${OUT_DIR}/csr.csv"
        fi
    fi
    if [[ -n "${CUSTOM_CSR_JSON}" ]]; then
        if [[ -f "${CUSTOM_CSR_JSON}" ]]; then
            copy_if_distinct "${CUSTOM_CSR_JSON}" "${OUT_DIR}/soc.json"
        elif [[ -f "${OUT_DIR}/${CUSTOM_CSR_JSON}" ]]; then
            copy_if_distinct "${OUT_DIR}/${CUSTOM_CSR_JSON}" "${OUT_DIR}/soc.json"
        fi
    fi

    if [[ -d "${OUT_DIR}/gateware" ]]; then
        BIT_CAND="$(find "${OUT_DIR}/gateware" -maxdepth 1 -type f -name '*.bit' | sort | head -n 1 || true)"
        if [[ -n "${BIT_CAND}" && -f "${BIT_CAND}" ]]; then
            copy_if_distinct "${BIT_CAND}" "${OUT_DIR}/fpga.bit"
        fi
        BIN_CAND="$(find "${OUT_DIR}/gateware" -maxdepth 1 -type f -name '*.bin' | sort | head -n 1 || true)"
        if [[ -n "${BIN_CAND}" && -f "${BIN_CAND}" ]]; then
            copy_if_distinct "${BIN_CAND}" "${OUT_DIR}/fpga.bin"
        fi
    fi
fi

if [[ "${SKIP_HOST_SW}" -eq 0 ]]; then
    BUILD_CC="${CROSS_CC:-${CC:-gcc}}"
    if [[ -n "${CROSS_AR:-}" ]]; then
        BUILD_AR="${CROSS_AR}"
    elif [[ -n "${CROSS_CC:-}" ]] && command -v "${CROSS_CC%-gcc}-ar" >/dev/null 2>&1; then
        BUILD_AR="${CROSS_CC%-gcc}-ar"
    else
        BUILD_AR="${AR:-ar}"
    fi
    if [[ -n "${CROSS_CXX:-}" ]]; then
        BUILD_CXX="${CROSS_CXX}"
    elif [[ -n "${CROSS_CC:-}" ]] && command -v "${CROSS_CC%-gcc}-g++" >/dev/null 2>&1; then
        BUILD_CXX="${CROSS_CC%-gcc}-g++"
    else
        BUILD_CXX="${CXX:-g++}"
    fi

    if command -v "${BUILD_CC}" >/dev/null 2>&1; then
        echo "[build.sh] Building liblitenpu.{so,a}, litenpu_diag, litenpu_demo, litenpu_post, litenpu_monitor with CC=${BUILD_CC} (mock backend: ${LITENPU_ENABLE_MOCK_BACKEND:-0})"
        make -C "${SCRIPT_DIR}" OUT_DIR="${OUT_DIR}" CC="${BUILD_CC}" AR="${BUILD_AR}" \
            LITENPU_ENABLE_MOCK_BACKEND="${LITENPU_ENABLE_MOCK_BACKEND:-0}" driver apps

        build_adapters "${OUT_DIR}" "${BUILD_CC}" "${BUILD_CXX}" "${BUILD_AR}" \
            "${LITENPU_ENABLE_MOCK_BACKEND:-0}"

        KDIR_PATH="${KDIR:-/lib/modules/$(uname -r)/build}"
        if [[ "${SKIP_KMOD}" -eq 0 ]]; then
            KMOD_DECISION="$(kmod_build_decision "${BUILD_CC}")"
            if [[ "${KMOD_DECISION}" == "cross-skip" ]]; then
                echo "[build.sh] Notice: compiler '${BUILD_CC}' does not target this host without cross-kernel KDIR plus ARCH/CROSS_COMPILE; skipping host-arch litenpu_npu.ko."
            elif [[ -d "${KDIR_PATH}" ]]; then
                echo "[build.sh] Building kernel module litenpu_npu.ko (KDIR=${KDIR_PATH}, ${KMOD_DECISION})"
                make -C "${SCRIPT_DIR}" OUT_DIR="${OUT_DIR}" KDIR="${KDIR_PATH}" kmod
            else
                echo "[build.sh] Notice: KDIR='${KDIR_PATH}' not found; skipping litenpu_npu.ko."
            fi
        fi

        if [[ "${WITH_LEGACY_POST}" -eq 1 ]]; then
            echo "[build.sh] Building legacy static demo_post"
            mkdir -p "${OUT_DIR}/obj_post"
            DEMO_CSR_CSV="${OUT_DIR}/csr.csv"
            if [[ ! -f "${DEMO_CSR_CSV}" && -f "${OUT_DIR}/soc/csr.csv" ]]; then
                DEMO_CSR_CSV="${OUT_DIR}/soc/csr.csv"
            fi
            if [[ ! -f "${DEMO_CSR_CSV}" ]]; then
                echo "Error: csr.csv not found under ${OUT_DIR}; cannot generate generated_demo_pkgs.h for legacy demo_post." >&2
                exit 1
            fi
            DEMO_PKGS_HDR="${OUT_DIR}/generated_demo_pkgs.h"
            rm -f "${DEMO_PKGS_HDR}"
            echo "[build.sh] Generating ${DEMO_PKGS_HDR} from ${DEMO_CSR_CSV}"
            "${PYTHON_BIN}" "${REPO_ROOT}/software/gen_demo_models.py" \
                --csr-csv "${DEMO_CSR_CSV}" \
                --out-header "${DEMO_PKGS_HDR}"
            "${BUILD_CC}" -std=c99 -O2 -Wall -Wextra -Werror \
                -I"${OUT_DIR}" \
                -I"${REPO_ROOT}/driver/include" \
                -I"${REPO_ROOT}/driver/include/internal" \
                -I"${REPO_ROOT}/driver/common" \
                -I"${REPO_ROOT}/software" \
                -c "${REPO_ROOT}/software/litenpu_demo_suite.c" \
                -o "${OUT_DIR}/obj_post/litenpu_demo_suite.o"
            "${BUILD_CC}" -std=c11 -O2 -Wall -Wextra -Werror \
                -I"${REPO_ROOT}/driver/include" \
                -I"${REPO_ROOT}/driver/include/internal" \
                -I"${REPO_ROOT}/driver/common" \
                -I"${REPO_ROOT}/software" \
                -c "${REPO_ROOT}/software/post_host/post_host_main.c" \
                -o "${OUT_DIR}/obj_post/post_host_main.o"
            "${BUILD_CC}" -O2 \
                "${OUT_DIR}/obj_post/post_host_main.o" \
                "${OUT_DIR}/obj_post/litenpu_demo_suite.o" \
                "${OUT_DIR}/liblitenpu.a" \
                -pthread -lm \
                -o "${OUT_DIR}/demo_post"
        fi
    else
        echo "[build.sh] Warning: compiler '${BUILD_CC}' not found on PATH; skipping host software build." >&2
    fi

    if [[ "${SKIP_PACKAGES}" -eq 0 ]]; then
        RV_SCRIPT_DIR="${REPO_ROOT}/deploy/riscv_linux"
        PY_PATH_ARG="${REPO_ROOT}/..${PYTHONPATH:+:${PYTHONPATH}}"
        if [[ -f "${OUT_DIR}/csr.csv" ]] && PYTHONPATH="${PY_PATH_ARG}" "${PYTHON_BIN}" -c "import numpy, onnx, litenpu" >/dev/null 2>&1; then
            echo "[build.sh] Preparing POST packages in ${OUT_DIR}/post"
            PYTHONPATH="${PY_PATH_ARG}" "${PYTHON_BIN}" "${RV_SCRIPT_DIR}/prepare_post_packages.py" \
                --csr-csv "${OUT_DIR}/csr.csv" \
                --out-dir "${OUT_DIR}/post" \
                --num-samples "${SAMPLES_N}"

            echo "[build.sh] Preparing model bundle in ${OUT_DIR}/models"
            MODEL_CMD=(
                "${PYTHON_BIN}" "${RV_SCRIPT_DIR}/prepare_model_bundle.py"
                --csr-csv "${OUT_DIR}/csr.csv"
                --out-dir "${OUT_DIR}/models"
                --num-samples "${SAMPLES_N}"
            )
            if [[ -n "${ONNX_PATH}" ]]; then
                MODEL_CMD+=(--onnx "${ONNX_PATH}")
            fi
            PYTHONPATH="${PY_PATH_ARG}" "${MODEL_CMD[@]}"
        elif [[ -f "${OUT_DIR}/soc.json" ]] && PYTHONPATH="${PY_PATH_ARG}" "${PYTHON_BIN}" -c "import numpy, onnx, litenpu" >/dev/null 2>&1; then
            echo "[build.sh] Preparing POST packages in ${OUT_DIR}/post from soc.json"
            PYTHONPATH="${PY_PATH_ARG}" "${PYTHON_BIN}" "${RV_SCRIPT_DIR}/prepare_post_packages.py" \
                --soc-json "${OUT_DIR}/soc.json" \
                --out-dir "${OUT_DIR}/post" \
                --num-samples "${SAMPLES_N}"
        fi
    fi
fi

echo "[build.sh] PCIe Linux demo bundle staged in: ${OUT_DIR}"
