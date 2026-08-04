#!/usr/bin/env bash
#SBATCH --job-name=cuml-dbscan-validation
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
#
# Supply --cpus-per-task, --mem, --time and any site-specific
# --partition/--account/--qos values on the sbatch command line.

set -euo pipefail

resolve_project_dir() {
  local submit_dir="${SLURM_SUBMIT_DIR:-${PWD}}"
  local candidate
  local -a candidates=()

  [[ -n "${CUML_BASED_ROOT_OVERRIDE:-}" ]] &&
    candidates+=("${CUML_BASED_ROOT_OVERRIDE}")
  candidates+=(
    "${submit_dir}"
    "${submit_dir}/.."
    "${submit_dir}/cuml_based"
    "${submit_dir}/cluster_ufv/cuml_based"
    "${submit_dir}/SSCAD 2026/cluster_ufv/cuml_based"
  )

  for candidate in "${candidates[@]}"; do
    if [[ -f "${candidate}/CMakeLists.txt" && -f "${candidate}/scripts/_cluster_common.sh" ]]; then
      (
        cd -- "${candidate}"
        pwd -P
      )
      return 0
    fi
  done

  printf \
    'ERROR: cannot locate cuml_based from SLURM_SUBMIT_DIR=%s; submit from cuml_based/ or set CUML_BASED_ROOT_OVERRIDE\n' \
    "${submit_dir}" >&2
  return 1
}

[[ -n "${SLURM_JOB_ID:-}" ]] || {
  printf 'ERROR: submit this file with sbatch; do not run it on the login node.\n' >&2
  exit 2
}

PROJECT_DIR="$(resolve_project_dir)"
RUN_ID="${SLURM_JOB_ID}"
LOG_DIR="${CUML_BASED_LOGS_DIR:-${PROJECT_DIR}/logs}/validation"
RESULT_DIR="${CUML_BASED_RESULTS_DIR:-${PROJECT_DIR}/results}/validation/${RUN_ID}"
BUILD_DIR="${CUML_BASED_BUILD_DIR:-${PROJECT_DIR}/build}"
BINARY="${CUML_BASED_BINARY:-${BUILD_DIR}/cuml_based_dbscan}"
mkdir -p -- "${LOG_DIR}" "${RESULT_DIR}"

LOG_FILE="${LOG_DIR}/${RUN_ID}.log"
STATUS_FILE="${RESULT_DIR}/job_status.txt"
SOURCE_TREE_SHA256='unset'

finish_job() {
  local status=$?
  trap - EXIT
  printf 'exit_status=%s\nfinished_at=%s\nsource_tree_sha256=%s\n' \
    "${status}" \
    "$(date --iso-8601=seconds 2>/dev/null || date)" \
    "${SOURCE_TREE_SHA256}" >"${STATUS_FILE}"
  exit "${status}"
}
trap finish_job EXIT

exec > >(tee -a "${LOG_FILE}") 2>&1

printf 'job_id=%s\nnode_list=%s\ncpus_per_task=%s\ncuda_visible_devices=%s\n' \
  "${SLURM_JOB_ID}" \
  "${SLURM_NODELIST:-unset}" \
  "${SLURM_CPUS_PER_TASK:-unset}" \
  "${CUDA_VISIBLE_DEVICES:-unset}"
printf 'project_dir=%s\nresult_dir=%s\nlog_file=%s\n' \
  "${PROJECT_DIR}" "${RESULT_DIR}" "${LOG_FILE}"

# shellcheck source=_cluster_common.sh
source "${PROJECT_DIR}/scripts/_cluster_common.sh"
cluster_load_modules
cluster_activate_python
cluster_configure_cpu_threads
cluster_require_gpu_job
PYTHON_PATH="$(cluster_python)"
SOURCE_TREE_SHA256="$(
  "${PYTHON_PATH}" "${PROJECT_DIR}/scripts/write_source_manifest.py" \
    --project-dir "${PROJECT_DIR}" \
    --output "${RESULT_DIR}/source_manifest.json"
)"
[[ "${SOURCE_TREE_SHA256}" =~ ^[0-9a-f]{64}$ ]] ||
  cluster_die "invalid source tree digest: ${SOURCE_TREE_SHA256}"
printf 'source_tree_sha256=%s\n' "${SOURCE_TREE_SHA256}"

CHECK_REQUIRE_GPU=1 \
  CHECK_REQUIRE_NVCC=1 \
  CHECK_REQUIRE_PYTHON=1 \
  UFV_PURGE_MODULES=0 \
  bash "${PROJECT_DIR}/scripts/check_cluster_environment.sh" |
  tee "${RESULT_DIR}/environment.txt"

command -v flock >/dev/null 2>&1 ||
  cluster_die 'flock is required to snapshot the shared build safely'
mkdir -p -- "${BUILD_DIR}"
exec 7>"${BUILD_DIR}/.cluster_build.lock"
flock 7

if [[ "${VALIDATION_SKIP_BUILD:-0}" != "1" ]]; then
  CUML_BASED_BUILD_DIR="${BUILD_DIR}" \
    CUML_BASED_BUILD_LOCK_HELD=1 \
    CUML_BASED_BUILD_TARGET=cuml_based_dbscan \
    UFV_PURGE_MODULES=0 \
    bash "${PROJECT_DIR}/scripts/build_cluster_ufv.sh" |
    tee "${RESULT_DIR}/build.log"
fi

if [[ ! -x "${BINARY}" && -x "${BUILD_DIR}/${CMAKE_BUILD_TYPE:-Release}/cuml_based_dbscan" ]]; then
  BINARY="${BUILD_DIR}/${CMAKE_BUILD_TYPE:-Release}/cuml_based_dbscan"
fi
[[ -x "${BINARY}" ]] ||
  cluster_die "cuml_based_dbscan is not executable: ${BINARY}"

VALIDATION_BINARY_DIR="${RESULT_DIR}/bin"
VALIDATION_BINARY="${VALIDATION_BINARY_DIR}/cuml_based_dbscan"
VALIDATION_BINARY_TEMP="${VALIDATION_BINARY}.tmp.$$"
mkdir -p -- "${VALIDATION_BINARY_DIR}"
cp -- "${BINARY}" "${VALIDATION_BINARY_TEMP}"
chmod 0755 "${VALIDATION_BINARY_TEMP}"
mv -f -- "${VALIDATION_BINARY_TEMP}" "${VALIDATION_BINARY}"
BINARY="${VALIDATION_BINARY}"
flock -u 7
exec 7>&-

[[ -d "${PROJECT_DIR}/tests" ]] ||
  cluster_die "validation test directory not found: ${PROJECT_DIR}/tests"
[[ -d "${PROJECT_DIR}/../tests" ]] ||
  cluster_die "runner test directory not found: ${PROJECT_DIR}/../tests"

"${PYTHON_PATH}" -c \
  'import cupy, cuml, sklearn; from cuml.cluster import DBSCAN; print("validation dependencies:", cupy.__version__, getattr(cuml, "__version__", "unknown"), sklearn.__version__)'

export CUML_BASED_BINARY="${BINARY}"
export DBSCAN_MULTI_BIN="${BINARY}"
export CUML_BASED_TEST_RESULTS_DIR="${RESULT_DIR}"

cd -- "${PROJECT_DIR}"
if [[ -n "${VALIDATION_COMMAND:-}" ]]; then
  cluster_log "running VALIDATION_COMMAND: ${VALIDATION_COMMAND}"
  bash -c "${VALIDATION_COMMAND}"
else
  "${PYTHON_PATH}" -c 'import pytest' >/dev/null 2>&1 ||
    cluster_die \
      'pytest is required for validation; install it in the environment on the login node or set VALIDATION_COMMAND'
  read -r -a pytest_extra_args <<<"${VALIDATION_PYTEST_ARGS:-}"
  "${PYTHON_PATH}" -m pytest \
    -q \
    -o junit_family=xunit1 \
    --junitxml="${RESULT_DIR}/pytest.xml" \
    "${pytest_extra_args[@]}" \
    "${PROJECT_DIR}/tests" \
    "${PROJECT_DIR}/../tests"
fi

cluster_log "validation outputs: ${RESULT_DIR}"
