#!/usr/bin/env bash
#SBATCH --job-name=cuml-dbscan-benchmark
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --output=slurm-%x-%A_%a.out
#SBATCH --error=slurm-%x-%A_%a.err
#
# Supply --array, --cpus-per-task, --mem, --time and any site-specific
# --partition/--account/--qos values on the sbatch command line.
# Each array task gets exactly one GPU and runs one resumable runner shard.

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
CLUSTER_DIR="$(cd -- "${PROJECT_DIR}/.." && pwd -P)"
RUNNER="${CLUSTER_DIR}/run_dbscan_cluster.py"
RUN_ID="${DBSCAN_RUN_ID:-job_${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID}}}"
[[ "${RUN_ID}" =~ ^[A-Za-z0-9._-]+$ ]] || {
  printf 'ERROR: DBSCAN_RUN_ID may contain only letters, digits, dot, underscore, and hyphen.\n' >&2
  exit 2
}

NUM_SHARDS="${DBSCAN_NUM_SHARDS:-1}"
SHARD_INDEX="${SLURM_ARRAY_TASK_ID:-${DBSCAN_SHARD_INDEX:-0}}"
[[ "${NUM_SHARDS}" =~ ^[1-9][0-9]*$ ]] || {
  printf 'ERROR: DBSCAN_NUM_SHARDS must be a positive integer.\n' >&2
  exit 2
}
[[ "${SHARD_INDEX}" =~ ^[0-9]+$ ]] &&
  (( SHARD_INDEX < NUM_SHARDS )) || {
  printf 'ERROR: shard index %s must be in [0, %s).\n' "${SHARD_INDEX}" "${NUM_SHARDS}" >&2
  exit 2
}

RESULT_ROOT="${CUML_BASED_RESULTS_DIR:-${PROJECT_DIR}/results}"
LOG_ROOT="${CUML_BASED_LOGS_DIR:-${PROJECT_DIR}/logs}"
OUTPUT_DIR="${DBSCAN_OUTPUT_DIR:-${RESULT_ROOT}/benchmark/${RUN_ID}}"
WORK_ROOT="${DBSCAN_WORK_DIR:-${OUTPUT_DIR}/work}"
WORK_DIR="${WORK_ROOT}/shard_${SHARD_INDEX}"
LOG_DIR="${LOG_ROOT}/benchmark/${RUN_ID}"
BUILD_DIR="${CUML_BASED_BUILD_DIR:-${PROJECT_DIR}/build}"
BINARY="${CUML_BASED_BINARY:-${BUILD_DIR}/cuml_based_dbscan}"
IMPLEMENTATION="${DBSCAN_IMPLEMENTATION:-all}"
case "${IMPLEMENTATION}" in
  experimental|cuml_based|all) ;;
  *)
    printf 'ERROR: DBSCAN_IMPLEMENTATION must be experimental, cuml_based, or all\n' >&2
    exit 2
    ;;
esac
DISTANCE_BACKEND="${DBSCAN_DISTANCE_BACKEND:-auto}"
case "${DISTANCE_BACKEND}" in
  auto|direct|tiled|cublas) ;;
  *)
    printf 'ERROR: DBSCAN_DISTANCE_BACKEND must be auto, direct, tiled, or cublas\n' >&2
    exit 2
    ;;
esac
GRAPH_BACKEND="${DBSCAN_GRAPH_BACKEND:-auto}"
case "${GRAPH_BACKEND}" in
  auto|csr|packed|streaming) ;;
  *)
    printf 'ERROR: DBSCAN_GRAPH_BACKEND must be auto, csr, packed, or streaming\n' >&2
    exit 2
    ;;
esac
RETAIN_KERNEL_OUTPUT_MODE="${DBSCAN_RETAIN_KERNEL_OUTPUT_MODE:-none}"
case "${RETAIN_KERNEL_OUTPUT_MODE}" in
  none|multi_minpts) ;;
  *)
    printf 'ERROR: DBSCAN_RETAIN_KERNEL_OUTPUT_MODE must be none or multi_minpts\n' >&2
    exit 2
    ;;
esac
mkdir -p -- "${OUTPUT_DIR}" "${WORK_DIR}" "${LOG_DIR}"

JOB_TAG="${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID}}_${SHARD_INDEX}"
LOG_FILE="${LOG_DIR}/${JOB_TAG}.log"
STATUS_FILE="${OUTPUT_DIR}/job_status_shard_${SHARD_INDEX}.txt"
SOURCE_TREE_SHA256='unset'

finish_job() {
  local status=$?
  trap - EXIT
  printf 'exit_status=%s\nfinished_at=%s\njob_id=%s\nshard_index=%s\nnum_shards=%s\nsource_tree_sha256=%s\n' \
    "${status}" \
    "$(date --iso-8601=seconds 2>/dev/null || date)" \
    "${SLURM_JOB_ID}" \
    "${SHARD_INDEX}" \
    "${NUM_SHARDS}" \
    "${SOURCE_TREE_SHA256}" >"${STATUS_FILE}"
  exit "${status}"
}
trap finish_job EXIT

exec > >(tee -a "${LOG_FILE}") 2>&1

printf 'job_id=%s\narray_job_id=%s\narray_task_id=%s\nnode_list=%s\n' \
  "${SLURM_JOB_ID}" \
  "${SLURM_ARRAY_JOB_ID:-unset}" \
  "${SLURM_ARRAY_TASK_ID:-unset}" \
  "${SLURM_NODELIST:-unset}"
printf 'project_dir=%s\noutput_dir=%s\nwork_dir=%s\nlog_file=%s\n' \
  "${PROJECT_DIR}" "${OUTPUT_DIR}" "${WORK_DIR}" "${LOG_FILE}"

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
    --output "${OUTPUT_DIR}/source_manifest_shard_${SHARD_INDEX}.json"
)"
[[ "${SOURCE_TREE_SHA256}" =~ ^[0-9a-f]{64}$ ]] ||
  cluster_die "invalid source tree digest: ${SOURCE_TREE_SHA256}"
printf 'source_tree_sha256=%s\n' "${SOURCE_TREE_SHA256}"
CUDA_ARCH="$(cluster_detect_cuda_arch)"
export CUDA_ARCH

if [[ "${IMPLEMENTATION}" != "experimental" &&
      ! -x "${BINARY}" &&
      -x "${BUILD_DIR}/${CMAKE_BUILD_TYPE:-Release}/cuml_based_dbscan" ]]; then
  BINARY="${BUILD_DIR}/${CMAKE_BUILD_TYPE:-Release}/cuml_based_dbscan"
fi

REQUIRE_NVCC=0
if [[ "${IMPLEMENTATION}" != "cuml_based" &&
      "${DBSCAN_NO_COMPILE:-0}" != "1" ]]; then
  REQUIRE_NVCC=1
fi
if [[ "${IMPLEMENTATION}" != "experimental" &&
      ! -x "${BINARY}" &&
      "${BENCHMARK_BUILD_IF_MISSING:-0}" == "1" ]]; then
  REQUIRE_NVCC=1
fi

CHECK_REQUIRE_GPU=1 \
  CHECK_REQUIRE_NVCC="${REQUIRE_NVCC}" \
  CHECK_REQUIRE_PYTHON=1 \
  UFV_PURGE_MODULES=0 \
  bash "${PROJECT_DIR}/scripts/check_cluster_environment.sh" |
  tee "${OUTPUT_DIR}/environment_shard_${SHARD_INDEX}.txt"

if [[ "${IMPLEMENTATION}" != "experimental" ]]; then
  command -v flock >/dev/null 2>&1 ||
    cluster_die 'flock is required to snapshot the shared build safely'
  mkdir -p -- "${BUILD_DIR}"
  exec 7>"${BUILD_DIR}/.cluster_build.lock"
  flock 7

  if [[ ! -x "${BINARY}" && "${BENCHMARK_BUILD_IF_MISSING:-0}" == "1" ]]; then
    [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]] ||
      cluster_die \
        'BENCHMARK_BUILD_IF_MISSING=1 is unsafe in an array; build once before submitting the shards'
    CUML_BASED_BUILD_DIR="${BUILD_DIR}" \
      CUML_BASED_BUILD_LOCK_HELD=1 \
      UFV_PURGE_MODULES=0 \
      bash "${PROJECT_DIR}/scripts/build_cluster_ufv.sh" |
      tee "${OUTPUT_DIR}/build_shard_${SHARD_INDEX}.log"
  fi
  if [[ ! -x "${BINARY}" &&
        -x "${BUILD_DIR}/${CMAKE_BUILD_TYPE:-Release}/cuml_based_dbscan" ]]; then
    BINARY="${BUILD_DIR}/${CMAKE_BUILD_TYPE:-Release}/cuml_based_dbscan"
  fi
  [[ -x "${BINARY}" ]] ||
    cluster_die \
      "prebuilt cuml_based_dbscan not found at ${BINARY}; build once before submitting the array (or set BENCHMARK_BUILD_IF_MISSING=1 for a single non-array job)"

  SHARD_BINARY_DIR="${WORK_DIR}/bin"
  SHARD_BINARY="${SHARD_BINARY_DIR}/cuml_based_dbscan"
  SHARD_BINARY_TEMP="${SHARD_BINARY}.tmp.$$"
  mkdir -p -- "${SHARD_BINARY_DIR}"
  cp -- "${BINARY}" "${SHARD_BINARY_TEMP}"
  chmod 0755 "${SHARD_BINARY_TEMP}"
  mv -f -- "${SHARD_BINARY_TEMP}" "${SHARD_BINARY}"
  BINARY="${SHARD_BINARY}"
  flock -u 7
  exec 7>&-
fi
[[ -f "${RUNNER}" ]] ||
  cluster_die "benchmark runner not found: ${RUNNER}"

runner_args=(
  --implementation "${IMPLEMENTATION}"
  --output-dir "${OUTPUT_DIR}"
  --work-dir "${WORK_DIR}"
  --cuda-arch "${CUDA_ARCH}"
  --num-shards "${NUM_SHARDS}"
  --shard-index "${SHARD_INDEX}"
)
if [[ "${IMPLEMENTATION}" != "experimental" ]]; then
  runner_args+=(
    --cuml-based-bin "${BINARY}"
    --distance-backend "${DISTANCE_BACKEND}"
    --graph-backend "${GRAPH_BACKEND}"
  )
fi

[[ -n "${DBSCAN_DATASETS:-}" ]] &&
  runner_args+=(--datasets "${DBSCAN_DATASETS}")
[[ -n "${DBSCAN_N_POINTS:-}" ]] &&
  runner_args+=(--n-points "${DBSCAN_N_POINTS}")
[[ -n "${DBSCAN_REPETICOES:-}" ]] &&
  runner_args+=(--repeticoes "${DBSCAN_REPETICOES}")
[[ -n "${DBSCAN_N_EPS:-}" ]] &&
  runner_args+=(--n-eps "${DBSCAN_N_EPS}")
[[ -n "${DBSCAN_N_MINPTS:-}" ]] &&
  runner_args+=(--n-minpts "${DBSCAN_N_MINPTS}")
[[ -n "${DBSCAN_SEED:-}" ]] &&
  runner_args+=(--seed "${DBSCAN_SEED}")
[[ -n "${DBSCAN_TIMEOUT_KERNEL_S:-}" ]] &&
  runner_args+=(--timeout-kernel-s "${DBSCAN_TIMEOUT_KERNEL_S}")
[[ -n "${DBSCAN_CUDA_SOURCE:-}" ]] &&
  runner_args+=(--cuda-source-file "${DBSCAN_CUDA_SOURCE}")
if [[ -n "${DBSCAN_OUTPUT_SUFFIX:-}" ]]; then
  if (( NUM_SHARDS > 1 )); then
    cluster_die \
      'DBSCAN_OUTPUT_SUFFIX is unsafe with multiple shards; let the runner generate its unique shard suffix'
  else
    runner_args+=(--output-suffix "${DBSCAN_OUTPUT_SUFFIX}")
  fi
fi
[[ "${DBSCAN_SKIP_CUML:-0}" == "1" ]] &&
  runner_args+=(--skip-cuml)
case "${DBSCAN_VALIDATE_KERNEL_OUTPUTS:-0}" in
  1) runner_args+=(--validate-kernel-outputs) ;;
  0) ;;
  *)
    cluster_die 'DBSCAN_VALIDATE_KERNEL_OUTPUTS must be 0 or 1'
    ;;
esac
runner_args+=(--retain-kernel-output-mode "${RETAIN_KERNEL_OUTPUT_MODE}")
case "${DBSCAN_WARMUP_CUDA:-1}" in
  1) runner_args+=(--warmup-cuda) ;;
  0) runner_args+=(--no-warmup-cuda) ;;
  *)
    cluster_die 'DBSCAN_WARMUP_CUDA must be 0 or 1'
    ;;
esac
[[ "${DBSCAN_NO_RESUME:-0}" == "1" ]] &&
  runner_args+=(--no-resume)
[[ "${DBSCAN_NO_COMPILE:-0}" == "1" ]] &&
  runner_args+=(--no-compile)
[[ "${DBSCAN_PROFILE_NVPROF:-0}" == "1" ]] &&
  runner_args+=(--profile-nvprof)
[[ "${DBSCAN_PRINT_NVPROF:-0}" == "1" ]] &&
  runner_args+=(--print-nvprof)
[[ -n "${DBSCAN_NVPROF_DIR:-}" ]] &&
  runner_args+=(--nvprof-dir "${DBSCAN_NVPROF_DIR}")

read -r -a runner_extra_args <<<"${DBSCAN_EXTRA_ARGS:-}"
runner_args+=("${runner_extra_args[@]}")

cd -- "${CLUSTER_DIR}"
printf 'benchmark command:'
printf ' %q' "${PYTHON_PATH}" "${RUNNER}" "${runner_args[@]}"
printf '\n'
"${PYTHON_PATH}" "${RUNNER}" "${runner_args[@]}"

cluster_log "benchmark shard ${SHARD_INDEX}/${NUM_SHARDS} outputs: ${OUTPUT_DIR}"
