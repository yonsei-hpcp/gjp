#!/usr/bin/env bash
# Installs libcudf (the cuDF C++ library used in the paper, v26.02) and its dependencies into third_party/libcudf.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(readlink -f "$SCRIPT_DIR/..")
LIBCUDF_PREFIX="${PROJECT_ROOT}/third_party/libcudf"
MAMBA_DIR="${PROJECT_ROOT}/third_party/.micromamba"
MICROMAMBA="${MAMBA_DIR}/bin/micromamba"

LIBCUDF_VERSION=${LIBCUDF_VERSION:-26.02.00}
CMAKE_SPEC=${CMAKE_SPEC:-cmake>=3.30.4,<4}
MICROMAMBA_VERSION=${MICROMAMBA_VERSION:-2.9.0-0}
MICROMAMBA_URL="https://github.com/mamba-org/micromamba-releases/releases/download/${MICROMAMBA_VERSION}/micromamba-linux-64"

require_cmd() {
    local cmd="$1"
    if ! command -v "$cmd" >/dev/null 2>&1; then
        echo "Required command not found: $cmd" >&2
        exit 1
    fi
}

detect_cuda_version() {
    if [[ -n "${CUDA_VERSION_PIN:-}" ]]; then
        echo "$CUDA_VERSION_PIN"
        return
    fi
    require_cmd nvcc
    nvcc --version | sed -n 's/.*release \([0-9]*\.[0-9]*\).*/\1/p'
}

ensure_micromamba() {
    if [[ -x "$MICROMAMBA" ]]; then
        return
    fi
    require_cmd curl
    mkdir -p "${MAMBA_DIR}/bin"
    echo "Fetching micromamba ${MICROMAMBA_VERSION}"
    curl -fL --retry 3 -o "${MICROMAMBA}.tmp" "$MICROMAMBA_URL"
    chmod +x "${MICROMAMBA}.tmp"
    mv "${MICROMAMBA}.tmp" "$MICROMAMBA"
}

ensure_libcudf() {
    if [[ -f "${LIBCUDF_PREFIX}/include/cudf/join/join.hpp" && -f "${LIBCUDF_PREFIX}/lib/libcudf.so" ]]; then
        echo "Found libcudf at ${LIBCUDF_PREFIX}"
        return
    fi
    if [[ -e "$LIBCUDF_PREFIX" ]]; then
        echo "libcudf directory exists but libcudf is missing:" >&2
        echo "  ${LIBCUDF_PREFIX}" >&2
        echo "Move or remove that directory, then rerun this script." >&2
        exit 1
    fi

    local cuda_version
    cuda_version=$(detect_cuda_version)
    if [[ -z "$cuda_version" ]]; then
        echo "Could not detect the CUDA version from nvcc; set CUDA_VERSION_PIN (e.g. 12.9)." >&2
        exit 1
    fi

    ensure_micromamba
    echo "Installing libcudf ${LIBCUDF_VERSION} (cuda-version=${cuda_version}) into ${LIBCUDF_PREFIX}"
    MAMBA_ROOT_PREFIX="$MAMBA_DIR" "$MICROMAMBA" create --yes \
        --prefix "$LIBCUDF_PREFIX" \
        --override-channels -c rapidsai -c conda-forge \
        "libcudf=${LIBCUDF_VERSION}" "cuda-version=${cuda_version}" "$CMAKE_SPEC"
    MAMBA_ROOT_PREFIX="$MAMBA_DIR" "$MICROMAMBA" clean --all --yes >/dev/null

    if [[ ! -f "${LIBCUDF_PREFIX}/include/cudf/join/join.hpp" || ! -f "${LIBCUDF_PREFIX}/lib/libcudf.so" ]]; then
        echo "Installed packages, but libcudf headers or library were not found." >&2
        exit 1
    fi
}

ensure_cmake() {
    if [[ -x "${LIBCUDF_PREFIX}/bin/cmake" ]]; then
        return
    fi
    ensure_micromamba
    echo "Installing ${CMAKE_SPEC} into ${LIBCUDF_PREFIX}"
    MAMBA_ROOT_PREFIX="$MAMBA_DIR" "$MICROMAMBA" install --yes --freeze-installed \
        --prefix "$LIBCUDF_PREFIX" \
        --override-channels -c rapidsai -c conda-forge "$CMAKE_SPEC"
    MAMBA_ROOT_PREFIX="$MAMBA_DIR" "$MICROMAMBA" clean --all --yes >/dev/null
}

check_gpu_arch() {
    if ! command -v nvidia-smi >/dev/null 2>&1 || ! command -v cuobjdump >/dev/null 2>&1; then
        return
    fi
    local cc sm
    cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d ' .')
    [[ -n "$cc" ]] || return
    sm="sm_${cc}"
    local elfs
    elfs=$(cuobjdump --list-elf "${LIBCUDF_PREFIX}/lib/libcudf.so" 2>/dev/null || true)
    if grep -q "\.${sm}\." <<<"$elfs"; then
        echo "libcudf.so contains device code for ${sm}"
    else
        echo "Warning: libcudf.so has no ${sm} device code; kernels will be JIT-compiled from PTX if available." >&2
    fi
}

ensure_libcudf
ensure_cmake
echo "libcudf $(cat "${LIBCUDF_PREFIX}/conda-meta/"libcudf-*.json | sed -n 's/.*"version": *"\([^"]*\)".*/\1/p' | head -n 1) is ready at ${LIBCUDF_PREFIX}"
check_gpu_arch
