#!/usr/bin/env bash
#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#
# Build and cache the RISC-V RV32IMA (no-RVC, soft-float ilp32, Sv32) Linux
# system stack for LiteNPU Mode 4 (`deploy/riscv_linux`):
#   - Userspace `rv32ima-linux-musl-gcc` wrapper + `musl-1.2.5` sysroot + pure
#     `rv32ima` PIC `crtbeginS.o`/`crtendS.o`
#   - OpenSBI v1.5.1 (configurable `FW_JUMP_ADDR`, `FW_JUMP_FDT_ADDR`)
#   - Linux 6.6.63 LTS `Image`
#   - Minimal dynamically linked BusyBox v1.36.1 rootfs base
#

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
if [[ -f "${REPO_ROOT}/env.sh" ]]; then
    # shellcheck disable=SC1091
    source "${REPO_ROOT}/env.sh"
fi

LINUX_VER="${LITENPU_LINUX_VER:-6.6.63}"
OPENSBI_VER="${LITENPU_OPENSBI_VER:-1.5.1}"
MUSL_VER="${LITENPU_MUSL_VER:-1.2.5}"
BUSYBOX_VER="${LITENPU_BUSYBOX_VER:-1.36.1}"

LINUX_URL="${LITENPU_LINUX_URL:-https://cdn.kernel.org/pub/linux/kernel/v6.x/linux-${LINUX_VER}.tar.xz}"
OPENSBI_URL="${LITENPU_OPENSBI_URL:-https://github.com/riscv-software-src/opensbi/archive/refs/tags/v${OPENSBI_VER}.tar.gz}"
MUSL_URL="${LITENPU_MUSL_URL:-https://musl.libc.org/releases/musl-${MUSL_VER}.tar.gz https://sources.buildroot.net/musl/musl-${MUSL_VER}.tar.gz https://deb.debian.org/debian/pool/main/m/musl/musl_${MUSL_VER}.orig.tar.gz}"
BUSYBOX_URL="${LITENPU_BUSYBOX_URL:-https://busybox.net/downloads/busybox-${BUSYBOX_VER}.tar.bz2 https://sources.buildroot.net/busybox/busybox-${BUSYBOX_VER}.tar.bz2}"

RAW_CACHE_DIR="${LITENPU_RISCV_CACHE_DIR:-${LITENPU_BUILD_DIR:-build}/riscv_linux_cache}"
OPENSBI_JUMP_ADDR="${LITENPU_OPENSBI_JUMP_ADDR:-0x40000000}"
OPENSBI_FDT_ADDR="${LITENPU_OPENSBI_FDT_ADDR:-0x40ef0000}"
ENABLE_CMA_DMABUF="${LITENPU_RISCV_ENABLE_CMA_DMABUF:-0}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
OUT_ENV_FILE=""
PRINT_ENV=0
JOBS="$(nproc 2>/dev/null || echo 4)"

log() {
    printf '[build_system_images] %s\n' "$*" >&2
}

die() {
    printf '[build_system_images] ERROR: %s\n' "$*" >&2
    exit 1
}

usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS...]

Build & cache RV32IMA musl toolchain, OpenSBI, Linux 6.6 LTS kernel,
and BusyBox rootfs base under \${LITENPU_RISCV_CACHE_DIR:-\${LITENPU_BUILD_DIR:-build}/riscv_linux_cache}.

Options:
  --cache-dir <DIR>    Override cache directory (default: ${RAW_CACHE_DIR})
  --out-env <FILE>     Write resolved shell environment exports to <FILE>
  --print-env          Print resolved shell environment exports to stdout
  --enable-cma-dmabuf  Layer configs/linux_rv32_litex_cma_dmabuf.config onto the
                       base RV32 kernel config (opt-in CMA + dma-buf + genalloc)
  --jobs <N>           Parallel make jobs (default: ${JOBS})
  -h, --help           Show this help message and exit

Environment Overrides:
  LITENPU_RISCV_OPENSBI_BIN    Prebuilt opensbi.bin (skips OpenSBI build)
  LITENPU_OPENSBI_JUMP_ADDR    OpenSBI FW_JUMP_ADDR (default: 0x40000000)
  LITENPU_OPENSBI_FDT_ADDR     OpenSBI FW_JUMP_FDT_ADDR fallback (default: 0x40ef0000)
  LITENPU_RISCV_ENABLE_CMA_DMABUF  Set to 1 to layer linux_rv32_litex_cma_dmabuf.config (default: 0)
  LITENPU_RISCV_KERNEL_IMAGE   Prebuilt Linux Image (requires LITENPU_RISCV_MODULES_DIR too)
  LITENPU_RISCV_MODULES_DIR    Prebuilt directory containing litenpu_npu.ko
  LITENPU_RISCV_SYSROOT        Prebuilt RV32IMA sysroot path
  LITENPU_RISCV_BUSYBOX_ROOT   Prebuilt BusyBox rootfs base directory
  RISCV_LINUX_CROSS_COMPILE    Prebuilt userspace toolchain prefix (skips musl build)
  PYTHON_BIN                   Python interpreter executable (default: python3)
EOF
}

require_arg() {
    if [[ "$1" -lt 2 ]]; then
        die "$2 requires an argument."
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        --cache-dir)
            require_arg "$#" "$1"
            RAW_CACHE_DIR="$2"
            shift 2
            ;;
        --cache-dir=*)
            RAW_CACHE_DIR="${1#*=}"
            shift
            ;;
        --out-env)
            require_arg "$#" "$1"
            OUT_ENV_FILE="$2"
            shift 2
            ;;
        --out-env=*)
            OUT_ENV_FILE="${1#*=}"
            shift
            ;;
        --print-env)
            PRINT_ENV=1
            shift
            ;;
        --enable-cma-dmabuf)
            ENABLE_CMA_DMABUF=1
            shift
            ;;
        --jobs)
            require_arg "$#" "$1"
            JOBS="$2"
            shift 2
            ;;
        --jobs=*)
            JOBS="${1#*=}"
            shift
            ;;
        *)
            die "Unknown option: $1 (use --help for usage)"
            ;;
    esac
done

resolve_path() {
    local p="$1"
    if [[ "${p}" == /* ]]; then
        printf '%s\n' "${p}"
    else
        printf '%s/%s\n' "${REPO_ROOT}" "${p}"
    fi
}

if [[ ! "${OPENSBI_JUMP_ADDR}" =~ ^0[xX][0-9a-fA-F]+$ ]]; then
    die "Invalid LITENPU_OPENSBI_JUMP_ADDR: '${OPENSBI_JUMP_ADDR}' (expected hex address e.g. 0x40000000)."
fi
if [[ ! "${OPENSBI_FDT_ADDR}" =~ ^0[xX][0-9a-fA-F]+$ ]]; then
    die "Invalid LITENPU_OPENSBI_FDT_ADDR: '${OPENSBI_FDT_ADDR}' (expected hex address e.g. 0x40ef0000)."
fi
if [[ "${ENABLE_CMA_DMABUF}" != "0" && "${ENABLE_CMA_DMABUF}" != "1" ]]; then
    die "Invalid LITENPU_RISCV_ENABLE_CMA_DMABUF: '${ENABLE_CMA_DMABUF}' (expected 0 or 1)."
fi
command -v "${PYTHON_BIN}" >/dev/null 2>&1 || die "Python interpreter not found: ${PYTHON_BIN}"

CACHE_DIR="$(resolve_path "${RAW_CACHE_DIR}")"
mkdir -p "${CACHE_DIR}" "${CACHE_DIR}/dl" "${CACHE_DIR}/src" "${CACHE_DIR}/build" \
         "${CACHE_DIR}/artifacts" "${CACHE_DIR}/artifacts/modules" \
         "${CACHE_DIR}/markers" "${CACHE_DIR}/bin"
CACHE_DIR="$(cd "${CACHE_DIR}" && pwd)"

# 1. Detect Bare-Metal RISC-V Compiler (OpenSBI + Linux Kernel) -------------------------------------

BAREMETAL_CC=""
for cand in riscv64-unknown-elf-gcc riscv32-unknown-elf-gcc; do
    if command -v "${cand}" >/dev/null 2>&1; then
        BAREMETAL_CC="$(command -v "${cand}")"
        break
    fi
done
if [[ -z "${BAREMETAL_CC}" ]]; then
    die "No bare-metal RISC-V GCC found (tried riscv64-unknown-elf-gcc, riscv32-unknown-elf-gcc)."
fi
BAREMETAL_CROSS="${BAREMETAL_CC%-gcc}-"
log "Bare-metal RISC-V compiler: ${BAREMETAL_CC}"

# Download & Extraction Helper ---------------------------------------------------------------------

download_file() {
    local urls="$1"
    local dst="$2"
    local part="${dst}.part"
    local url=""
    for url in ${urls}; do
        rm -f "${part}"
        log "Downloading ${url} -> ${dst}"
        if command -v curl >/dev/null 2>&1; then
            if curl -fL --retry 1 --connect-timeout 10 -o "${part}" "${url}"; then
                mv -f "${part}" "${dst}"
                return 0
            fi
        elif command -v wget >/dev/null 2>&1; then
            if wget -T 15 -t 2 -O "${part}" "${url}"; then
                mv -f "${part}" "${dst}"
                return 0
            fi
        else
            die "Neither curl nor wget is available to download ${url}."
        fi
        log "Download failed from ${url}, trying next mirror if available..."
    done
    rm -f "${part}"
    die "Failed to download ${dst} from any mirror: ${urls}"
}

verify_archive() {
    local archive="$1"
    case "${archive}" in
        *.tar.xz)  tar -tJf "${archive}" >/dev/null ;;
        *.tar.gz)  tar -tzf "${archive}" >/dev/null ;;
        *.tar.bz2) tar -tjf "${archive}" >/dev/null ;;
        *)         tar -tf  "${archive}" >/dev/null ;;
    esac
}

ensure_source() {
    local url="$1"
    local archive_name="$2"
    local expected_dir="$3"
    local archive_path="${CACHE_DIR}/dl/${archive_name}"
    local src_path="${CACHE_DIR}/src/${expected_dir}"
    local marker="${src_path}/.litenpu_extracted"

    if [[ -f "${marker}" ]]; then
        printf '%s\n' "${src_path}"
        return 0
    fi

    if [[ ! -f "${archive_path}" ]] || ! verify_archive "${archive_path}" 2>/dev/null; then
        rm -f "${archive_path}"
        download_file "${url}" "${archive_path}"
        verify_archive "${archive_path}" || die "Corrupt archive downloaded: ${archive_path}"
    fi

    rm -rf "${src_path}"
    log "Extracting ${archive_name} -> ${CACHE_DIR}/src"
    case "${archive_name}" in
        *.tar.xz)  tar -xJf "${archive_path}" -C "${CACHE_DIR}/src" ;;
        *.tar.gz)  tar -xzf "${archive_path}" -C "${CACHE_DIR}/src" ;;
        *.tar.bz2) tar -xjf "${archive_path}" -C "${CACHE_DIR}/src" ;;
        *)         tar -xf  "${archive_path}" -C "${CACHE_DIR}/src" ;;
    esac
    [[ -d "${src_path}" ]] || die "Expected extracted directory not found: ${src_path}"
    touch "${marker}"
    printf '%s\n' "${src_path}"
}

# 2. Userspace rv32ima-linux-musl Toolchain & musl-1.2.5 Sysroot -----------------------------------

RV32_SYSROOT="${LITENPU_RISCV_SYSROOT:-${CACHE_DIR}/sysroot}"
RV32_CC=""
RV32_AR=""
RV32_STRIP=""
RV32_OBJDUMP=""
RV32_READELF=""

if [[ -n "${RISCV_LINUX_CROSS_COMPILE:-}" ]]; then
    RV32_CC="${RISCV_LINUX_CROSS_COMPILE}gcc"
    command -v "${RV32_CC}" >/dev/null 2>&1 || die "RISCV_LINUX_CROSS_COMPILE gcc not found: ${RV32_CC}"
    RV32_AR="${RISCV_LINUX_CROSS_COMPILE}ar"
    RV32_STRIP="${RISCV_LINUX_CROSS_COMPILE}strip"
    RV32_OBJDUMP="${RISCV_LINUX_CROSS_COMPILE}objdump"
    RV32_READELF="${RISCV_LINUX_CROSS_COMPILE}readelf"
    if [[ -z "${LITENPU_RISCV_SYSROOT:-}" ]]; then
        RV32_SYSROOT="$("${RV32_CC}" -print-sysroot 2>/dev/null || true)"
    fi
    log "Using caller RISCV_LINUX_CROSS_COMPILE=${RISCV_LINUX_CROSS_COMPILE}"
else
    mkdir -p "${RV32_SYSROOT}/usr/lib" "${RV32_SYSROOT}/lib"
    RV32_SYSROOT="$(cd "${RV32_SYSROOT}" && pwd)"

    RV32_CC="${CACHE_DIR}/bin/rv32ima-linux-musl-gcc"
    RV32_AR="${CACHE_DIR}/bin/rv32ima-linux-musl-ar"
    RV32_STRIP="${CACHE_DIR}/bin/rv32ima-linux-musl-strip"
    RV32_OBJDUMP="${CACHE_DIR}/bin/rv32ima-linux-musl-objdump"
    RV32_READELF="${CACHE_DIR}/bin/rv32ima-linux-musl-readelf"

    if ! command -v riscv32-amd-linux-gnu-gcc >/dev/null 2>&1 && \
       ! command -v riscv32-linux-gnu-gcc >/dev/null 2>&1 && \
       ! command -v riscv64-linux-gnu-gcc >/dev/null 2>&1 && \
       ! command -v riscv64-unknown-linux-gnu-gcc >/dev/null 2>&1; then
        declare -F litenpu_source_vivado >/dev/null && litenpu_source_vivado || true
    fi

    HOST_RISCV_LINUX_CC=""
    for cand in riscv32-amd-linux-gnu-gcc riscv32-linux-gnu-gcc riscv64-linux-gnu-gcc riscv64-unknown-linux-gnu-gcc; do
        if command -v "${cand}" >/dev/null 2>&1; then
            HOST_RISCV_LINUX_CC="$(command -v "${cand}")"
            break
        fi
    done
    if [[ -z "${HOST_RISCV_LINUX_CC}" ]]; then
        die "No RISC-V Linux GCC supporting -shared ELF linking found (tried riscv32-amd-linux-gnu-gcc, riscv32-linux-gnu-gcc, riscv64-linux-gnu-gcc)."
    fi
    HOST_LINUX_PREFIX="${HOST_RISCV_LINUX_CC%-gcc}-"

    PURE_RV32IA_LIBGCC="$("${BAREMETAL_CC}" -march=rv32ima -mabi=ilp32 -print-libgcc-file-name)"
    if [[ ! -f "${PURE_RV32IA_LIBGCC}" ]]; then
        PURE_RV32IA_LIBGCC="$("${BAREMETAL_CC}" -march=rv32ia -mabi=ilp32 -print-libgcc-file-name)"
    fi
    [[ -f "${PURE_RV32IA_LIBGCC}" ]] || die "Pure rv32ia/ilp32 libgcc.a not found via ${BAREMETAL_CC}"
    GCC_INC_DIR="$("${HOST_RISCV_LINUX_CC}" -print-file-name=include)"
    SPECS_FILE="${RV32_SYSROOT}/lib/musl-rv32ima.specs"
    TOOLCHAIN_MARKER="${CACHE_DIR}/markers/toolchain_rv32ima_v4.done"
    TOOLCHAIN_KEY="sysroot=${RV32_SYSROOT}|cc=${HOST_RISCV_LINUX_CC}|libgcc=${PURE_RV32IA_LIBGCC}|inc=${GCC_INC_DIR}"

    if [[ ! -f "${TOOLCHAIN_MARKER}" || \
          "$(cat "${TOOLCHAIN_MARKER}" 2>/dev/null || true)" != "${TOOLCHAIN_KEY}" || \
          ! -f "${SPECS_FILE}" || \
          ! -x "${RV32_CC}" || \
          ! -e "${RV32_SYSROOT}/lib/ld-musl-riscv32-sf.so.1" ]]; then
        log "Host RISC-V Linux compiler for wrapper: ${HOST_RISCV_LINUX_CC}"
        log "Pure rv32ia/ilp32 libgcc.a: ${PURE_RV32IA_LIBGCC}"

        # 2a. Linux UAPI headers
        if [[ ! -f "${CACHE_DIR}/markers/uapi_headers.done" || ! -f "${RV32_SYSROOT}/usr/include/linux/version.h" ]]; then
            LINUX_SRC="$(ensure_source "${LINUX_URL}" "linux-${LINUX_VER}.tar.xz" "linux-${LINUX_VER}")"
            HDR_BUILD="${CACHE_DIR}/build/linux-headers-${LINUX_VER}"
            mkdir -p "${HDR_BUILD}"
            log "Installing Linux ${LINUX_VER} UAPI headers into ${RV32_SYSROOT}/usr"
            make -C "${LINUX_SRC}" O="${HDR_BUILD}" ARCH=riscv INSTALL_HDR_PATH="${RV32_SYSROOT}/usr" headers_install >/dev/null
            touch "${CACHE_DIR}/markers/uapi_headers.done"
        fi

        # 2b. Pure rv32ima PIC crtbeginS.o / crtendS.o (avoids any Vitis rv32imac crtbegin*.o)
        CRT_BUILD_DIR="${CACHE_DIR}/build/crt_rv32ima"
        mkdir -p "${CRT_BUILD_DIR}"
        cat > "${CRT_BUILD_DIR}/crtbeginS.c" <<'EOF'
void *__dso_handle __attribute__((visibility("hidden"))) = &__dso_handle;
EOF
        cat > "${CRT_BUILD_DIR}/crtendS.c" <<'EOF'
static const char __litenpu_crtend_anchor __attribute__((unused)) = 0;
EOF
        "${HOST_RISCV_LINUX_CC}" -march=rv32ima -mabi=ilp32 -mno-relax -fPIC -O2 -Wall -Wextra -Werror \
            -c "${CRT_BUILD_DIR}/crtbeginS.c" -o "${RV32_SYSROOT}/usr/lib/crtbeginS.o"
        "${HOST_RISCV_LINUX_CC}" -march=rv32ima -mabi=ilp32 -mno-relax -fPIC -O2 -Wall -Wextra -Werror \
            -c "${CRT_BUILD_DIR}/crtendS.c" -o "${RV32_SYSROOT}/usr/lib/crtendS.o"
        cp -f "${RV32_SYSROOT}/usr/lib/crtbeginS.o" "${RV32_SYSROOT}/usr/lib/crtbegin.o"
        cp -f "${RV32_SYSROOT}/usr/lib/crtendS.o" "${RV32_SYSROOT}/usr/lib/crtend.o"

        # 2c. Build musl-1.2.5
        if [[ ! -f "${CACHE_DIR}/markers/musl.done" || ! -f "${RV32_SYSROOT}/usr/lib/libc.so" ]]; then
            MUSL_SRC="$(ensure_source "${MUSL_URL}" "musl-${MUSL_VER}.tar.gz" "musl-${MUSL_VER}")"
            MUSL_BUILD="${CACHE_DIR}/build/musl-${MUSL_VER}"
            rm -rf "${MUSL_BUILD}"
            mkdir -p "${MUSL_BUILD}"
            log "Configuring & building musl ${MUSL_VER} (rv32ima / ilp32 soft-float)"
            (
                cd "${MUSL_BUILD}"
                CC="${HOST_RISCV_LINUX_CC}" \
                CFLAGS="-O2 -march=rv32ima -mabi=ilp32 -mno-relax" \
                LIBCC="${PURE_RV32IA_LIBGCC}" \
                CROSS_COMPILE="${HOST_LINUX_PREFIX}" \
                AR="${HOST_LINUX_PREFIX}ar" \
                RANLIB="${HOST_LINUX_PREFIX}ranlib" \
                "${MUSL_SRC}/configure" \
                    --target=riscv32-linux-musl \
                    --prefix=/usr \
                    --syslibdir=/lib >&2
                make -j"${JOBS}" CROSS_COMPILE="${HOST_LINUX_PREFIX}" AR="${HOST_LINUX_PREFIX}ar" RANLIB="${HOST_LINUX_PREFIX}ranlib" >&2
                make DESTDIR="${RV32_SYSROOT}" CROSS_COMPILE="${HOST_LINUX_PREFIX}" install >&2
            )
            touch "${CACHE_DIR}/markers/musl.done"
        fi

        # Ensure relocatable dynamic linker symlinks inside ${RV32_SYSROOT}/lib
        ln -sf ../usr/lib/libc.so "${RV32_SYSROOT}/lib/libc.so"
        ln -sf libc.so "${RV32_SYSROOT}/lib/ld-musl-riscv32-sf.so.1"

        # 2d. Custom musl-rv32ima.specs & rv32ima-linux-musl-* wrappers
        cat > "${SPECS_FILE}" <<EOF
%rename cpp_options old_cpp_options

*cpp_options:
-nostdinc -isystem ${RV32_SYSROOT}/usr/include -isystem ${GCC_INC_DIR} %(old_cpp_options)

*cc1:
%(cc1_cpu) -nostdinc -isystem ${RV32_SYSROOT}/usr/include -isystem ${GCC_INC_DIR} -march=rv32ima -mabi=ilp32 -mno-relax

*link_libgcc:
${PURE_RV32IA_LIBGCC}

*libgcc:
${PURE_RV32IA_LIBGCC}

*startfile:
%{!shared: %{static-pie:${RV32_SYSROOT}/usr/lib/rcrt1.o} %{!static-pie:%{pie:${RV32_SYSROOT}/usr/lib/Scrt1.o} %{!pie:${RV32_SYSROOT}/usr/lib/crt1.o}}} ${RV32_SYSROOT}/usr/lib/crti.o %{shared|pie|static-pie:${RV32_SYSROOT}/usr/lib/crtbeginS.o;:${RV32_SYSROOT}/usr/lib/crtbegin.o}

*endfile:
%{shared|pie|static-pie:${RV32_SYSROOT}/usr/lib/crtendS.o;:${RV32_SYSROOT}/usr/lib/crtend.o} ${RV32_SYSROOT}/usr/lib/crtn.o

*lib:
%{pthread:-lpthread} -lc

*link:
-m elf32lriscv -nostdlib %{shared:-shared} %{static:-static} %{static-pie:-static -pie --no-dynamic-linker -z text} %{rdynamic:-export-dynamic} %{!shared:%{!static:%{!static-pie:%{!r:-dynamic-linker /lib/ld-musl-riscv32-sf.so.1}}}} -L${RV32_SYSROOT}/usr/lib -L${RV32_SYSROOT}/lib
EOF

        cat > "${RV32_CC}" <<EOF
#!/usr/bin/env sh
for arg in "\$@"; do
    if [ "\$arg" = "-print-sysroot" ]; then
        printf '%s\n' "${RV32_SYSROOT}"
        exit 0
    fi
done
exec "${HOST_RISCV_LINUX_CC}" -specs "${SPECS_FILE}" --sysroot="${RV32_SYSROOT}" -march=rv32ima -mabi=ilp32 -mno-relax "\$@"
EOF
        chmod +x "${RV32_CC}"

        for tool in ar strip objdump readelf; do
            real_tool=""
            if command -v "${HOST_LINUX_PREFIX}${tool}" >/dev/null 2>&1; then
                real_tool="$(command -v "${HOST_LINUX_PREFIX}${tool}")"
            elif command -v "${BAREMETAL_CROSS}${tool}" >/dev/null 2>&1; then
                real_tool="$(command -v "${BAREMETAL_CROSS}${tool}")"
            else
                die "Required binutils tool '${tool}' not found."
            fi
            cat > "${CACHE_DIR}/bin/rv32ima-linux-musl-${tool}" <<EOF
#!/usr/bin/env sh
exec "${real_tool}" "\$@"
EOF
            chmod +x "${CACHE_DIR}/bin/rv32ima-linux-musl-${tool}"
        done

        printf '%s\n' "${TOOLCHAIN_KEY}" > "${TOOLCHAIN_MARKER}"
        log "Cached rv32ima-linux-musl toolchain in ${CACHE_DIR}/bin"
    fi
fi

# Helper: Ensure bare-metal RISC-V gcc/ld can also link PIE (OpenSBI) & DSOs (Linux vDSO) ------

ELF_CC=""
ELF_LD=""
resolve_elf_linker_for_kernel() {
    if [[ -n "${ELF_CC}" && -n "${ELF_LD}" ]]; then
        return 0
    fi
    ELF_CC="${BAREMETAL_CROSS}gcc"
    ELF_LD="${BAREMETAL_CROSS}ld"
    if ! "${ELF_CC}" -fuse-ld=bfd -fPIE -nostdlib -Wl,-pie -x c /dev/null -o /dev/null >/dev/null 2>&1 || \
       ! "${ELF_LD}" --version >/dev/null 2>&1; then
        if ! command -v riscv32-amd-linux-gnu-ld.bfd >/dev/null 2>&1 && \
           ! command -v riscv32-linux-gnu-ld.bfd >/dev/null 2>&1 && \
           ! command -v riscv64-linux-gnu-ld.bfd >/dev/null 2>&1; then
            declare -F litenpu_source_vivado >/dev/null && litenpu_source_vivado || true
        fi
        local pie_ldbfd=""
        for cand in riscv32-amd-linux-gnu-ld.bfd riscv32-linux-gnu-ld.bfd riscv64-linux-gnu-ld.bfd riscv64-unknown-linux-gnu-ld.bfd; do
            if command -v "${cand}" >/dev/null 2>&1; then
                pie_ldbfd="$(command -v "${cand}")"
                break
            fi
        done
        [[ -n "${pie_ldbfd}" ]] || die "Bare-metal ld lacks -pie/-shared support and no fallback ld.bfd found."
        local elf_ld_dir="${CACHE_DIR}/bin/elf_ld"
        mkdir -p "${elf_ld_dir}"
        printf '#!/usr/bin/env sh\nexec "%s" "$@"\n' "${pie_ldbfd}" > "${elf_ld_dir}/ld.bfd"
        printf '#!/usr/bin/env sh\nexec "%s" "$@"\n' "${pie_ldbfd}" > "${elf_ld_dir}/ld"
        chmod +x "${elf_ld_dir}/ld.bfd" "${elf_ld_dir}/ld"
        ELF_CC="${BAREMETAL_CROSS}gcc -B ${elf_ld_dir}"
        ELF_LD="${elf_ld_dir}/ld.bfd"
        log "Using PIE/DSO-capable linker for OpenSBI/Linux: ${pie_ldbfd}"
    fi
}

# 3. OpenSBI v1.5.1 (FW_JUMP) ----------------------------------------------------------------------

OPENSBI_ADDR_KEY="${OPENSBI_JUMP_ADDR}_${OPENSBI_FDT_ADDR}"
OPENSBI_BIN="${LITENPU_RISCV_OPENSBI_BIN:-${CACHE_DIR}/artifacts/opensbi_${OPENSBI_ADDR_KEY}.bin}"
OPENSBI_MARKER="${CACHE_DIR}/markers/opensbi_v2_${OPENSBI_VER}_${OPENSBI_ADDR_KEY}.done"
if [[ -n "${LITENPU_RISCV_OPENSBI_BIN:-}" ]]; then
    [[ -f "${OPENSBI_BIN}" ]] || die "LITENPU_RISCV_OPENSBI_BIN not found: ${OPENSBI_BIN}"
    log "Using prebuilt OPENSBI_BIN=${OPENSBI_BIN}"
else
    if [[ ! -f "${OPENSBI_MARKER}" || ! -f "${OPENSBI_BIN}" ]]; then
        OPENSBI_SRC="$(ensure_source "${OPENSBI_URL}" "opensbi-${OPENSBI_VER}.tar.gz" "opensbi-${OPENSBI_VER}")"
        OPENSBI_BUILD="${CACHE_DIR}/build/opensbi-${OPENSBI_VER}"
        rm -rf "${OPENSBI_BUILD}"
        "${PYTHON_BIN}" - "${OPENSBI_SRC}/firmware/fw_base.S" "${OPENSBI_SRC}/platform/generic/configs/defconfig" <<'PY'
import sys
from pathlib import Path

fw_base = Path(sys.argv[1])
fw_txt = fw_base.read_text(encoding="utf-8")
old_block = """#ifdef FW_FDT_PATH
\t/* Override previous arg1 */
\tlla\ta1, fw_fdt_bin
#endif"""
new_block = """#ifdef FW_FDT_PATH
\t/* Override previous arg1 */
\tlla\ta1, fw_fdt_bin
#elif defined(FW_JUMP_FDT_ADDR)
\t/* Fallback when bootloader (e.g. LiteX SFL serialboot) passes a1 == 0 */
\tbnez\ta1, 1f
\tli\ta1, FW_JUMP_FDT_ADDR
1:
#endif"""
if "FW_JUMP_FDT_ADDR" not in fw_txt.split("fw_platform_init")[0]:
    assert old_block in fw_txt, f"Expected FW_FDT_PATH block not found in {fw_base}"
    fw_base.write_text(fw_txt.replace(old_block, new_block, 1), encoding="utf-8")

defcfg = Path(sys.argv[2])
def_txt = defcfg.read_text(encoding="utf-8")
if "CONFIG_SERIAL_SEMIHOSTING=y" in def_txt:
    defcfg.write_text(
        def_txt.replace("CONFIG_SERIAL_SEMIHOSTING=y", "# CONFIG_SERIAL_SEMIHOSTING is not set"),
        encoding="utf-8",
    )
PY
        resolve_elf_linker_for_kernel
        log "Building OpenSBI v${OPENSBI_VER} (rv32ima_zicsr_zifencei, FW_JUMP=${OPENSBI_JUMP_ADDR}, FDT=${OPENSBI_FDT_ADDR})"
        make -C "${OPENSBI_SRC}" -j"${JOBS}" \
            O="${OPENSBI_BUILD}" \
            PLATFORM=generic \
            PLATFORM_RISCV_XLEN=32 \
            PLATFORM_RISCV_ISA=rv32ima_zicsr_zifencei \
            PLATFORM_RISCV_ABI=ilp32 \
            FW_JUMP=y \
            FW_JUMP_ADDR="${OPENSBI_JUMP_ADDR}" \
            FW_JUMP_FDT_ADDR="${OPENSBI_FDT_ADDR}" \
            CC="${ELF_CC}" \
            LD="${ELF_LD}" \
            CROSS_COMPILE="${BAREMETAL_CROSS}" >&2
        cp -f "${OPENSBI_BUILD}/platform/generic/firmware/fw_jump.bin" "${OPENSBI_BIN}"
        cp -f "${OPENSBI_BUILD}/platform/generic/firmware/fw_jump.elf" "${CACHE_DIR}/artifacts/fw_jump_${OPENSBI_ADDR_KEY}.elf"
        touch "${OPENSBI_MARKER}"
    fi
fi

# 4. Linux 6.6 LTS Kernel --------------------------------------------------------------------------

if [[ "${ENABLE_CMA_DMABUF}" == "1" ]]; then
    DEFAULT_KERNEL_IMAGE="${CACHE_DIR}/artifacts/Image_cma_dmabuf"
    DEFAULT_VMLINUX="${CACHE_DIR}/artifacts/vmlinux_cma_dmabuf"
    DEFAULT_KERNEL_BUILD_DIR="${CACHE_DIR}/build/linux-${LINUX_VER}-cma-dmabuf"
    KERNEL_DONE_MARKER="${CACHE_DIR}/markers/linux_strict_devmem_cma_dmabuf_v1.done"
else
    DEFAULT_KERNEL_IMAGE="${CACHE_DIR}/artifacts/Image"
    DEFAULT_VMLINUX="${CACHE_DIR}/artifacts/vmlinux"
    DEFAULT_KERNEL_BUILD_DIR="${CACHE_DIR}/build/linux-${LINUX_VER}"
    KERNEL_DONE_MARKER="${CACHE_DIR}/markers/linux_strict_devmem_v1.done"
fi

KERNEL_IMAGE="${LITENPU_RISCV_KERNEL_IMAGE:-${DEFAULT_KERNEL_IMAGE}}"
MODULES_DIR="${LITENPU_RISCV_MODULES_DIR:-${CACHE_DIR}/artifacts/modules}"
KERNEL_BUILD_DIR="${LITENPU_RISCV_KERNEL_BUILD_DIR:-${DEFAULT_KERNEL_BUILD_DIR}}"

if [[ -n "${LITENPU_RISCV_KERNEL_IMAGE:-}" && -n "${LITENPU_RISCV_MODULES_DIR:-}" ]]; then
    [[ -f "${KERNEL_IMAGE}" ]] || die "LITENPU_RISCV_KERNEL_IMAGE not found: ${KERNEL_IMAGE}"
    [[ -d "${MODULES_DIR}" ]] || die "LITENPU_RISCV_MODULES_DIR not found: ${MODULES_DIR}"
    log "Using prebuilt KERNEL_IMAGE=${KERNEL_IMAGE} and MODULES_DIR=${MODULES_DIR}"
elif [[ -n "${LITENPU_RISCV_KERNEL_IMAGE:-}" || -n "${LITENPU_RISCV_MODULES_DIR:-}" ]]; then
    die "Both LITENPU_RISCV_KERNEL_IMAGE and LITENPU_RISCV_MODULES_DIR must be set together for prebuilt kernel artifacts (got LITENPU_RISCV_KERNEL_IMAGE='${LITENPU_RISCV_KERNEL_IMAGE:-}', LITENPU_RISCV_MODULES_DIR='${LITENPU_RISCV_MODULES_DIR:-}'). Set both (plus LITENPU_RISCV_KERNEL_BUILD_DIR if building out-of-tree modules) or unset both to build from source."
else
    if [[ ! -f "${KERNEL_DONE_MARKER}" || \
          ! -f "${KERNEL_IMAGE}" ]]; then
        LINUX_SRC="$(ensure_source "${LINUX_URL}" "linux-${LINUX_VER}.tar.xz" "linux-${LINUX_VER}")"
        KBUILD="${KERNEL_BUILD_DIR}"
        KCONFIG_FRAGS=("${SCRIPT_DIR}/configs/linux_rv32_litex.config")
        if [[ "${ENABLE_CMA_DMABUF}" == "1" ]]; then
            KCONFIG_FRAGS+=("${SCRIPT_DIR}/configs/linux_rv32_litex_cma_dmabuf.config")
        fi
        for frag in "${KCONFIG_FRAGS[@]}"; do
            [[ -f "${frag}" ]] || die "Kernel config fragment not found: ${frag}"
        done

        resolve_elf_linker_for_kernel
        if [[ -e "${LINUX_SRC}/.config" || \
              -d "${LINUX_SRC}/include/config" || \
              -d "${LINUX_SRC}/include/generated" || \
              -d "${LINUX_SRC}/arch/riscv/include/generated" ]]; then
            log "Cleaning leftover in-tree generated files in ${LINUX_SRC} (mrproper)"
            make -C "${LINUX_SRC}" ARCH=riscv mrproper >&2
        fi
        if [[ -f "${KBUILD}/.config" ]]; then
            log "Incrementally updating Linux ${LINUX_VER} .config (${KCONFIG_FRAGS[*]} + olddefconfig)"
            "${LINUX_SRC}/scripts/kconfig/merge_config.sh" -m -O "${KBUILD}" \
                "${KBUILD}/.config" "${KCONFIG_FRAGS[@]}" >&2
            make -C "${LINUX_SRC}" O="${KBUILD}" ARCH=riscv CROSS_COMPILE="${BAREMETAL_CROSS}" \
                CC="${ELF_CC}" LD="${ELF_LD}" olddefconfig >&2
        else
            rm -rf "${KBUILD}"
            mkdir -p "${KBUILD}"
            log "Configuring Linux ${LINUX_VER} (allnoconfig + ${KCONFIG_FRAGS[*]})"
            make -C "${LINUX_SRC}" O="${KBUILD}" ARCH=riscv CROSS_COMPILE="${BAREMETAL_CROSS}" \
                CC="${ELF_CC}" LD="${ELF_LD}" allnoconfig >&2
            "${LINUX_SRC}/scripts/kconfig/merge_config.sh" -m -O "${KBUILD}" \
                "${KBUILD}/.config" "${KCONFIG_FRAGS[@]}" >&2
            make -C "${LINUX_SRC}" O="${KBUILD}" ARCH=riscv CROSS_COMPILE="${BAREMETAL_CROSS}" \
                CC="${ELF_CC}" LD="${ELF_LD}" olddefconfig >&2
        fi

        grep -q '^CONFIG_32BIT=y$' "${KBUILD}/.config" || die "Kernel .config missing CONFIG_32BIT=y"
        if grep -q '^CONFIG_RISCV_ISA_C=y$' "${KBUILD}/.config"; then
            die "Kernel .config unexpectedly enabled CONFIG_RISCV_ISA_C=y (VexRiscv has no RVC)."
        fi
        if grep -q '^CONFIG_FPU=y$' "${KBUILD}/.config"; then
            die "Kernel .config unexpectedly enabled CONFIG_FPU=y (VexRiscv has no FPU)."
        fi
        grep -q '^CONFIG_SERIAL_LITEUART_CONSOLE=y$' "${KBUILD}/.config" || die "Kernel .config missing CONFIG_SERIAL_LITEUART_CONSOLE=y"
        grep -q '^CONFIG_STRICT_DEVMEM=y$' "${KBUILD}/.config" || die "Kernel .config missing CONFIG_STRICT_DEVMEM=y"
        if [[ "${ENABLE_CMA_DMABUF}" == "1" ]]; then
            for req_cfg in \
                CONFIG_CMA \
                CONFIG_DMA_CMA \
                CONFIG_OF_RESERVED_MEM \
                CONFIG_DMA_SHARED_BUFFER \
                CONFIG_GENERIC_ALLOCATOR; do
                grep -q "^${req_cfg}=y\$" "${KBUILD}/.config" || die "CMA/dma-buf kernel .config missing ${req_cfg}=y"
            done
            for forbid_cfg in CONFIG_DRM CONFIG_MEDIA_SUPPORT CONFIG_VIDEO_DEV; do
                if grep -Eq "^${forbid_cfg}=(y|m)\$" "${KBUILD}/.config"; then
                    die "Kernel .config unexpectedly enabled ${forbid_cfg}"
                fi
            done
        fi

        log "Building Linux ${LINUX_VER} Image"
        make -C "${LINUX_SRC}" O="${KBUILD}" ARCH=riscv CROSS_COMPILE="${BAREMETAL_CROSS}" \
            CC="${ELF_CC}" LD="${ELF_LD}" -j"${JOBS}" Image modules >&2

        cp -f "${KBUILD}/arch/riscv/boot/Image" "${KERNEL_IMAGE}"
        cp -f "${KBUILD}/vmlinux" "${DEFAULT_VMLINUX}"
        touch "${KERNEL_DONE_MARKER}"
    fi
fi

# 5. BusyBox v1.36.1 Dynamic Rootfs Base -----------------------------------------------------------

BUSYBOX_ROOT="${LITENPU_RISCV_BUSYBOX_ROOT:-${CACHE_DIR}/artifacts/busybox_root}"
if [[ -n "${LITENPU_RISCV_BUSYBOX_ROOT:-}" ]]; then
    [[ -d "${BUSYBOX_ROOT}" ]] || die "LITENPU_RISCV_BUSYBOX_ROOT not found: ${BUSYBOX_ROOT}"
    log "Using prebuilt BUSYBOX_ROOT=${BUSYBOX_ROOT}"
else
    if [[ ! -f "${CACHE_DIR}/markers/busybox_v2.done" || ! -x "${BUSYBOX_ROOT}/bin/busybox" ]]; then
        BUSYBOX_SRC="$(ensure_source "${BUSYBOX_URL}" "busybox-${BUSYBOX_VER}.tar.bz2" "busybox-${BUSYBOX_VER}")"
        BB_BUILD="${CACHE_DIR}/build/busybox-${BUSYBOX_VER}"
        rm -rf "${BB_BUILD}" "${BUSYBOX_ROOT}"
        mkdir -p "${BB_BUILD}" "${BUSYBOX_ROOT}"

        log "Configuring & building BusyBox ${BUSYBOX_VER} (rv32ima dynamic musl)"
        make -C "${BUSYBOX_SRC}" O="${BB_BUILD}" allnoconfig >&2

        BB_CFG="${BB_BUILD}/.config"
        "${PYTHON_BIN}" - "${BB_CFG}" "${BUSYBOX_ROOT}" <<'PY'
import re
import sys
from pathlib import Path

cfg_path = Path(sys.argv[1])
prefix = sys.argv[2]
lines = cfg_path.read_text(encoding="utf-8").splitlines()

overrides = {
    "CONFIG_HAVE_DOT_CONFIG": "y",
    "CONFIG_PLATFORM_LINUX": "y",
    "CONFIG_LFS": "y",
    "CONFIG_SHOW_USAGE": "y",
    "CONFIG_FEATURE_VERBOSE_USAGE": "y",
    "CONFIG_LONG_OPTS": "y",
    "CONFIG_INSTALL_APPLET_SYMLINKS": "y",
    "CONFIG_PREFIX": f'"{prefix}"',
    "CONFIG_EXTRA_CFLAGS": '"-O2 -march=rv32ima -mabi=ilp32 -mno-relax"',
    "CONFIG_NO_DEBUG_LIB": "y",
    # Shell & init helpers
    "CONFIG_SH_IS_ASH": "y",
    "CONFIG_BASH_IS_NONE": "y",
    "CONFIG_ASH": "y",
    "CONFIG_ASH_OPTIMIZE_FOR_SIZE": "y",
    "CONFIG_ASH_INTERNAL_GLOB": "y",
    "CONFIG_ASH_BASH_COMPAT": "y",
    "CONFIG_ASH_JOB_CONTROL": "y",
    "CONFIG_ASH_ALIAS": "y",
    "CONFIG_ASH_ECHO": "y",
    "CONFIG_ASH_PRINTF": "y",
    "CONFIG_ASH_TEST": "y",
    "CONFIG_FEATURE_SH_MATH": "y",
    "CONFIG_FEATURE_EDITING": "y",
    "CONFIG_FEATURE_TAB_COMPLETION": "y",
    "CONFIG_CTTYHACK": "y",
    "CONFIG_SETSID": "y",
    # Core utilities & system tools
    "CONFIG_MOUNT": "y",
    "CONFIG_FEATURE_MOUNT_FLAGS": "y",
    "CONFIG_FEATURE_MOUNT_FSTAB": "y",
    "CONFIG_UMOUNT": "y",
    "CONFIG_FEATURE_UMOUNT_ALL": "y",
    "CONFIG_INSMOD": "y",
    "CONFIG_FEATURE_CMDLINE_MODULE_OPTIONS": "y",
    "CONFIG_RMMOD": "y",
    "CONFIG_LSMOD": "y",
    "CONFIG_FEATURE_LSMOD_PRETTY_2_6_OUTPUT": "y",
    "CONFIG_LS": "y",
    "CONFIG_FEATURE_LS_FILETYPES": "y",
    "CONFIG_FEATURE_LS_FOLLOWLINKS": "y",
    "CONFIG_CAT": "y",
    "CONFIG_ECHO": "y",
    "CONFIG_GREP": "y",
    "CONFIG_EGREP": "y",
    "CONFIG_FGREP": "y",
    "CONFIG_PS": "y",
    "CONFIG_FEATURE_PS_WIDE": "y",
    "CONFIG_TOP": "y",
    "CONFIG_FEATURE_TOP_CPU_USAGE_PERCENTAGE": "y",
    "CONFIG_FREE": "y",
    "CONFIG_DMESG": "y",
    "CONFIG_FEATURE_DMESG_PRETTY": "y",
    "CONFIG_UNAME": "y",
    "CONFIG_MKDIR": "y",
    "CONFIG_MKNOD": "y",
    "CONFIG_CHMOD": "y",
    "CONFIG_CP": "y",
    "CONFIG_RM": "y",
    "CONFIG_MV": "y",
    "CONFIG_LN": "y",
    "CONFIG_SLEEP": "y",
    "CONFIG_HALT": "y",
    "CONFIG_POWEROFF": "y",
    "CONFIG_REBOOT": "y",
    "CONFIG_ENV": "y",
    "CONFIG_WC": "y",
    "CONFIG_HEAD": "y",
    "CONFIG_TAIL": "y",
    "CONFIG_HEXDUMP": "y",
    "CONFIG_OD": "y",
}

seen = set()
out = []
for line in lines:
    m = re.match(r"^(?:#\s+)?(CONFIG_[A-Za-z0-9_]+)(?:=|\s+is not set)", line)
    if m and m.group(1) in overrides:
        sym = m.group(1)
        seen.add(sym)
        val = overrides[sym]
        if val == "n":
            out.append(f"# {sym} is not set")
        else:
            out.append(f"{sym}={val}")
    else:
        out.append(line)

for sym, val in overrides.items():
    if sym not in seen:
        out.append(f"# {sym} is not set" if val == "n" else f"{sym}={val}")

cfg_path.write_text("\n".join(out) + "\n", encoding="utf-8")
PY

        yes "" | make -C "${BB_BUILD}" oldconfig >/dev/null 2>&1 || true
        make -C "${BB_BUILD}" -j"${JOBS}" \
            ARCH=riscv \
            CC="${RV32_CC}" \
            AR="${RV32_AR}" \
            STRIP="${RV32_STRIP}" \
            HOSTCC="${HOSTCC:-gcc}" \
            CONFIG_PREFIX="${BUSYBOX_ROOT}" \
            install >&2

        if [[ ! -e "${BUSYBOX_ROOT}/bin/sh" && -x "${BUSYBOX_ROOT}/bin/busybox" ]]; then
            ln -sf busybox "${BUSYBOX_ROOT}/bin/sh"
        fi
        touch "${CACHE_DIR}/markers/busybox_v2.done"
    fi
fi

# 6. Export Resolved Environment -------------------------------------------------------------------

if [[ -n "${BAREMETAL_CC:-}" ]]; then
    resolve_elf_linker_for_kernel
fi

emit_env() {
    cat <<EOF
export RV32_CC=$(printf '%q' "${RV32_CC}")
export RV32_AR=$(printf '%q' "${RV32_AR}")
export RV32_STRIP=$(printf '%q' "${RV32_STRIP}")
export RV32_OBJDUMP=$(printf '%q' "${RV32_OBJDUMP}")
export RV32_READELF=$(printf '%q' "${RV32_READELF}")
export RV32_SYSROOT=$(printf '%q' "${RV32_SYSROOT}")
export OPENSBI_BIN=$(printf '%q' "${OPENSBI_BIN}")
export OPENSBI_JUMP_ADDR=$(printf '%q' "${OPENSBI_JUMP_ADDR}")
export OPENSBI_FDT_ADDR=$(printf '%q' "${OPENSBI_FDT_ADDR}")
export KERNEL_IMAGE=$(printf '%q' "${KERNEL_IMAGE}")
export MODULES_DIR=$(printf '%q' "${MODULES_DIR}")
export KERNEL_BUILD_DIR=$(printf '%q' "${KERNEL_BUILD_DIR}")
export KERNEL_CROSS_COMPILE=$(printf '%q' "${BAREMETAL_CROSS}")
export KERNEL_CC=$(printf '%q' "${ELF_CC}")
export KERNEL_LD=$(printf '%q' "${ELF_LD}")
export BUSYBOX_ROOT=$(printf '%q' "${BUSYBOX_ROOT}")
EOF
}

if [[ -n "${OUT_ENV_FILE}" ]]; then
    mkdir -p "$(dirname "${OUT_ENV_FILE}")"
    emit_env > "${OUT_ENV_FILE}"
    log "Wrote environment file: ${OUT_ENV_FILE}"
fi

if [[ "${PRINT_ENV}" -eq 1 ]]; then
    emit_env
fi
