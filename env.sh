#!/usr/bin/env bash
# Single source of truth for LiteNPU default environment variables.
# Safe under `set -euo pipefail`; caller overrides always take precedence.

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

if [[ -f "${repo_root}/.env.local" ]]; then
    # shellcheck disable=SC1091
    source "${repo_root}/.env.local"
fi

export LITENPU_BUILD_DIR="${LITENPU_BUILD_DIR:-build}"

if [[ -z "${ORT_INCLUDE_DIR:-}" || -z "${ORT_LIB_DIR:-}" ]]; then
    if [[ "${LITENPU_BUILD_DIR}" == /* ]]; then
        _litenpu_build_root="${LITENPU_BUILD_DIR}"
    else
        _litenpu_build_root="${repo_root}/${LITENPU_BUILD_DIR}"
    fi
    _litenpu_ort_sdk_dir="${_litenpu_build_root}/ort_sdk"
    if [[ -z "${ORT_INCLUDE_DIR:-}" && -d "${_litenpu_ort_sdk_dir}" ]]; then
        for _ort_dir in "${_litenpu_ort_sdk_dir}"/onnxruntime-*; do
            if [[ -f "${_ort_dir}/include/onnxruntime_ep_c_api.h" ]]; then
                export ORT_INCLUDE_DIR="${_ort_dir}/include"
                break
            fi
        done
        unset _ort_dir
    fi
    if [[ -z "${ORT_LIB_DIR:-}" && -n "${ORT_INCLUDE_DIR:-}" && -d "${ORT_INCLUDE_DIR%/include}/lib" ]]; then
        export ORT_LIB_DIR="${ORT_INCLUDE_DIR%/include}/lib"
    fi
    unset _litenpu_ort_sdk_dir _litenpu_build_root
fi

litenpu_source_vivado() {
    if ! command -v vivado >/dev/null 2>&1 && [[ -n "${LITEX_ENV_VIVADO:-}" ]]; then
        local _settings="${LITEX_ENV_VIVADO}/settings64.sh"
        if [[ -f "${_settings}" ]]; then
            local _had_nounset=0
            if [[ $- == *u* ]]; then
                _had_nounset=1
                set +u
            fi
            # shellcheck disable=SC1090
            source "${_settings}"
            if [[ ${_had_nounset} -eq 1 ]]; then
                set -u
            fi
        elif [[ -d "${LITEX_ENV_VIVADO}/bin" ]] && [[ ":${PATH:-}:" != *":${LITEX_ENV_VIVADO}/bin:"* ]]; then
            export PATH="${LITEX_ENV_VIVADO}/bin${PATH:+:${PATH}}"
        fi
    fi
}
