#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(
  cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1
  pwd -P
)"
# shellcheck source=_cluster_common.sh
source "${SCRIPT_DIR}/_cluster_common.sh"

cluster_load_modules
cluster_activate_python

command -v nvcc >/dev/null 2>&1 ||
  cluster_die 'nvcc is not on PATH after loading the environment'
command -v cmake >/dev/null 2>&1 ||
  cluster_die 'cmake is not on PATH after loading the environment'
[[ -f "${CUML_BASED_ROOT}/CMakeLists.txt" ]] ||
  cluster_die "CMakeLists.txt not found in ${CUML_BASED_ROOT}"

CUDA_ARCH="$(cluster_detect_cuda_arch)"
export CUDA_ARCH
export CUDAARCHS="${CUDA_ARCH}"

BUILD_DIR="${CUML_BASED_BUILD_DIR:-${CUML_BASED_ROOT}/build}"
BUILD_TYPE="${CMAKE_BUILD_TYPE:-Release}"
BUILD_JOBS="${CUML_BASED_BUILD_JOBS:-${SLURM_CPUS_PER_TASK:-1}}"
BUILD_TARGET="${CUML_BASED_BUILD_TARGET:-}"
NVCC_PATH="$(command -v nvcc)"

[[ "${BUILD_JOBS}" =~ ^[1-9][0-9]*$ ]] ||
  cluster_die "CUML_BASED_BUILD_JOBS must be a positive integer, got '${BUILD_JOBS}'"

mkdir -p -- "${BUILD_DIR}"

BUILD_LOCK_OWNED=0
release_build_lock() {
  if [[ "${BUILD_LOCK_OWNED}" == "1" ]]; then
    flock -u 7 || true
    exec 7>&-
  fi
}
trap release_build_lock EXIT

if [[ "${CUML_BASED_BUILD_LOCK_HELD:-0}" != "1" ]]; then
  command -v flock >/dev/null 2>&1 ||
    cluster_die 'flock is required to serialize the shared build directory'
  exec 7>"${BUILD_DIR}/.cluster_build.lock"
  flock 7
  BUILD_LOCK_OWNED=1
fi

cluster_log "source directory: ${CUML_BASED_ROOT}"
cluster_log "build directory: ${BUILD_DIR}"
cluster_log "nvcc: ${NVCC_PATH}"
cluster_log "CUDA_ARCH: ${CUDA_ARCH}"
cluster_log "build type: ${BUILD_TYPE}"
cluster_log "parallel build jobs: ${BUILD_JOBS}"

cmake \
  -S "${CUML_BASED_ROOT}" \
  -B "${BUILD_DIR}" \
  -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
  -DCMAKE_CUDA_COMPILER="${NVCC_PATH}" \
  -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
  -DDBSCAN_CUDA_ARCH="${CUDA_ARCH}"

build_args=(--build "${BUILD_DIR}" --parallel "${BUILD_JOBS}")
if [[ -n "${BUILD_TARGET}" ]]; then
  build_args+=(--target "${BUILD_TARGET}")
fi
cmake "${build_args[@]}"

BINARY="${CUML_BASED_BINARY:-${BUILD_DIR}/cuml_based_dbscan}"
if [[ ! -x "${BINARY}" && -x "${BUILD_DIR}/${BUILD_TYPE}/cuml_based_dbscan" ]]; then
  BINARY="${BUILD_DIR}/${BUILD_TYPE}/cuml_based_dbscan"
fi

if [[ -x "${BINARY}" ]]; then
  cluster_log "binary ready: ${BINARY}"
elif [[ -z "${BUILD_TARGET}" || "${BUILD_TARGET}" == "cuml_based_dbscan" ]]; then
  cluster_die "build completed but cuml_based_dbscan was not found under ${BUILD_DIR}"
else
  cluster_warn "custom target '${BUILD_TARGET}' built; cuml_based_dbscan was not checked"
fi
