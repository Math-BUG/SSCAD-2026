#!/usr/bin/env bash
#SBATCH --job-name=sscad-dbscan-full
#SBATCH --partition=scientific
#SBATCH --account=scientific
#SBATCH --qos=scientific-qos
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=512G
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
#
# Complete SSCAD benchmark in one Slurm submission. The job builds the
# cuml_based executable once, starts one resumable shard per allocated GPU,
# waits for every shard, and performs the strict merge automatically.

set -Eeuo pipefail

[[ -n "${SLURM_JOB_ID:-}" ]] || {
  printf 'ERROR: submit this file with sbatch; do not run it on the login node.\n' >&2
  exit 2
}
[[ -z "${SLURM_ARRAY_TASK_ID:-}" ]] || {
  printf 'ERROR: submit_full_benchmark.sbatch must not be submitted with --array.\n' >&2
  exit 2
}

resolve_project_dir() {
  # sbatch copies this file to Slurm's private spool before executing it, so
  # BASH_SOURCE[0] points at .../spool/.../slurm_script rather than at the
  # repository. Locate the project from the submission directory instead.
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
    if [[ -f "${candidate}/CMakeLists.txt" &&
          -f "${candidate}/scripts/_cluster_common.sh" ]]; then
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

PROJECT_DIR="$(resolve_project_dir)"
SCRIPT_DIR="${PROJECT_DIR}/scripts"

# shellcheck source=_cluster_common.sh
source "${SCRIPT_DIR}/_cluster_common.sh"

CLUSTER_DIR="$(cd -- "${PROJECT_DIR}/.." && pwd -P)"
RUNNER="${CLUSTER_DIR}/run_dbscan_cluster.py"
WORKER_SCRIPT="${SCRIPT_DIR}/submit_benchmark.sbatch"

[[ -f "${RUNNER}" ]] ||
  cluster_die "benchmark runner not found: ${RUNNER}"
[[ -f "${WORKER_SCRIPT}" ]] ||
  cluster_die "benchmark worker not found: ${WORKER_SCRIPT}"

# ---------------------------------------------------------------------------
# Complete benchmark configuration. These defaults can still be overridden
# by exporting variables in the shell before calling sbatch.
# ---------------------------------------------------------------------------
export DBSCAN_RUN_ID="${DBSCAN_RUN_ID:-benchmark_completo}"
export DBSCAN_IMPLEMENTATION="${DBSCAN_IMPLEMENTATION:-all}"
export DBSCAN_DISTANCE_BACKEND="${DBSCAN_DISTANCE_BACKEND:-auto}"
export DBSCAN_GRAPH_BACKEND="${DBSCAN_GRAPH_BACKEND:-auto}"
export DBSCAN_DATASETS="${DBSCAN_DATASETS:-heterogeneous_blobs_2d,heterogeneous_blobs_4d,heterogeneous_blobs_12d,heterogeneous_blobs_14d,heterogeneous_blobs_16d,heterogeneous_blobs_20d,heterogeneous_blobs_32d,heterogeneous_blobs_64d,heterogeneous_blobs_128d,heterogeneous_blobs_256d,dense_blobs_2d,dense_blobs_12d,dense_blobs_14d,dense_blobs_16d,dense_blobs_32d,dense_blobs_64d,dense_blobs_128d,dense_blobs_256d,spiral_2d,spiral_12d,spiral_14d,spiral_16d,moons_10d,moons_12d,moons_14d,moons_16d,rings_10d,rings_12d,rings_14d,rings_16d}"
export DBSCAN_N_POINTS="${DBSCAN_N_POINTS:-4000,16000}"
export DBSCAN_REPETICOES="${DBSCAN_REPETICOES:-3}"
export DBSCAN_N_EPS="${DBSCAN_N_EPS:-3}"
export DBSCAN_N_MINPTS="${DBSCAN_N_MINPTS:-4}"
export DBSCAN_SEED="${DBSCAN_SEED:-42}"
export DBSCAN_TIMEOUT_KERNEL_S="${DBSCAN_TIMEOUT_KERNEL_S:-7200}"
export DBSCAN_MAX_GRAPH_MBYTES="${DBSCAN_MAX_GRAPH_MBYTES:-12288}"
export DBSCAN_SKIP_CUML="${DBSCAN_SKIP_CUML:-0}"
export DBSCAN_WARMUP_CUDA="${DBSCAN_WARMUP_CUDA:-1}"
export DBSCAN_NO_RESUME="${DBSCAN_NO_RESUME:-0}"
export DBSCAN_NO_COMPILE="${DBSCAN_NO_COMPILE:-0}"
export DBSCAN_PREFLIGHT="${DBSCAN_PREFLIGHT:-1}"
export DBSCAN_VALIDATE_KERNEL_OUTPUTS="${DBSCAN_VALIDATE_KERNEL_OUTPUTS:-1}"

[[ "${DBSCAN_RUN_ID}" =~ ^[A-Za-z0-9._-]+$ ]] ||
  cluster_die \
    'DBSCAN_RUN_ID may contain only letters, digits, dot, underscore, and hyphen'
[[ -z "${DBSCAN_EXTRA_ARGS:-}" ]] ||
  cluster_die \
    'DBSCAN_EXTRA_ARGS is disabled in the full wrapper because it can invalidate shard and merge arguments'
[[ -z "${DBSCAN_OUTPUT_SUFFIX:-}" ]] ||
  cluster_die \
    'DBSCAN_OUTPUT_SUFFIX is disabled in the full wrapper; shard filenames are managed automatically'
case "${DBSCAN_IMPLEMENTATION}" in
  experimental|cuml_based|all) ;;
  *) cluster_die 'DBSCAN_IMPLEMENTATION must be experimental, cuml_based, or all' ;;
esac
case "${DBSCAN_DISTANCE_BACKEND}" in
  auto|direct|tiled|cublas) ;;
  *) cluster_die 'DBSCAN_DISTANCE_BACKEND must be auto, direct, tiled, or cublas' ;;
esac
case "${DBSCAN_GRAPH_BACKEND}" in
  auto|csr|packed|streaming) ;;
  *) cluster_die 'DBSCAN_GRAPH_BACKEND must be auto, csr, packed, or streaming' ;;
esac
case "${CUML_BASED_BUILD_TARGET:-}" in
  ""|cuml_based_dbscan) ;;
  *)
    cluster_die \
      'submit_full_benchmark.sbatch only accepts CUML_BASED_BUILD_TARGET=cuml_based_dbscan'
    ;;
esac
export CUML_BASED_BUILD_TARGET=cuml_based_dbscan
for boolean_name in \
  DBSCAN_SKIP_CUML \
  DBSCAN_WARMUP_CUDA \
  DBSCAN_NO_RESUME \
  DBSCAN_NO_COMPILE \
  DBSCAN_PREFLIGHT \
  DBSCAN_VALIDATE_KERNEL_OUTPUTS
do
  case "${!boolean_name}" in
    0|1) ;;
    *) cluster_die "${boolean_name} must be 0 or 1" ;;
  esac
done
if [[ "${DBSCAN_WARMUP_CUDA}" == "0" &&
      ( "${DBSCAN_IMPLEMENTATION}" != "cuml_based" ||
        "${DBSCAN_SKIP_CUML}" != "1" ) ]]; then
  cluster_die \
    'DBSCAN_WARMUP_CUDA=0 is supported only with DBSCAN_IMPLEMENTATION=cuml_based and DBSCAN_SKIP_CUML=1'
fi

export UFV_MODULES="${UFV_MODULES:-GCCcore/13.3.0 CUDA/12.6.0 Python/3.12.3-GCCcore-13.3.0 CMake/3.29.3-GCCcore-13.3.0}"
export CUML_BASED_ROOT_OVERRIDE="${PROJECT_DIR}"

absolute_from_project() {
  local value="$1"
  if [[ "${value}" == /* ]]; then
    printf '%s\n' "${value}"
  else
    printf '%s/%s\n' "${PROJECT_DIR}" "${value}"
  fi
}

RESULT_ROOT="$(absolute_from_project "${CUML_BASED_RESULTS_DIR:-results}")"
LOG_ROOT="$(absolute_from_project "${CUML_BASED_LOGS_DIR:-logs}")"
BUILD_DIR="$(absolute_from_project "${CUML_BASED_BUILD_DIR:-build}")"
export CUML_BASED_RESULTS_DIR="${RESULT_ROOT}"
export CUML_BASED_LOGS_DIR="${LOG_ROOT}"
export CUML_BASED_BUILD_DIR="${BUILD_DIR}"
if [[ -n "${CUML_BASED_BINARY:-}" ]]; then
  CUML_BASED_BINARY="$(absolute_from_project "${CUML_BASED_BINARY}")"
  export CUML_BASED_BINARY
fi
DBSCAN_OUTPUT_DIR="$(
  absolute_from_project \
    "${DBSCAN_OUTPUT_DIR:-${RESULT_ROOT}/benchmark/${DBSCAN_RUN_ID}}"
)"
DBSCAN_WORK_DIR="$(
  absolute_from_project "${DBSCAN_WORK_DIR:-${DBSCAN_OUTPUT_DIR}/work}"
)"
export DBSCAN_OUTPUT_DIR
export DBSCAN_WORK_DIR
LOG_DIR="${LOG_ROOT}/benchmark/${DBSCAN_RUN_ID}"
STATUS_FILE="${DBSCAN_OUTPUT_DIR}/job_status.txt"
mkdir -p -- \
  "${DBSCAN_OUTPUT_DIR}" \
  "${DBSCAN_WORK_DIR}" \
  "${LOG_DIR}" \
  "${BUILD_DIR}"

command -v flock >/dev/null 2>&1 ||
  cluster_die 'flock is required to protect a resumable benchmark run'
RUN_LOCK_FILE="${DBSCAN_OUTPUT_DIR}/.submission.lock"
exec 9>"${RUN_LOCK_FILE}"
flock -n 9 ||
  cluster_die \
    "another job is already writing DBSCAN_RUN_ID=${DBSCAN_RUN_ID}; choose another run ID or wait"

PIDS=()
SOURCE_TREE_SHA256='unset'
write_job_status() {
  local state="$1"
  local exit_status="$2"
  local temporary="${STATUS_FILE}.tmp.${SLURM_JOB_ID}"

  printf 'state=%s\nexit_status=%s\nupdated_at=%s\njob_id=%s\nrun_id=%s\nnum_shards=%s\nsource_tree_sha256=%s\n' \
    "${state}" \
    "${exit_status}" \
    "$(date --iso-8601=seconds 2>/dev/null || date)" \
    "${SLURM_JOB_ID}" \
    "${DBSCAN_RUN_ID}" \
    "${DBSCAN_NUM_SHARDS:-unset}" \
    "${SOURCE_TREE_SHA256}" >"${temporary}"
  mv -f -- "${temporary}" "${STATUS_FILE}"
}

finish_job() {
  local status=$?
  local pid
  local state='FAILED'

  trap - EXIT INT TERM
  if (( status != 0 )); then
    for pid in "${PIDS[@]:-}"; do
      kill "${pid}" >/dev/null 2>&1 || true
    done
    for pid in "${PIDS[@]:-}"; do
      wait "${pid}" >/dev/null 2>&1 || true
    done
  fi
  (( status == 0 )) && state='COMPLETED'
  write_job_status "${state}" "${status}"
  exit "${status}"
}
trap finish_job EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
write_job_status 'RUNNING' 'running'

printf 'job_id=%s\nnode_list=%s\nsubmit_dir=%s\nproject_dir=%s\n' \
  "${SLURM_JOB_ID}" \
  "${SLURM_NODELIST:-unset}" \
  "${SLURM_SUBMIT_DIR:-unset}" \
  "${PROJECT_DIR}"
printf 'run_id=%s\nimplementation=%s\ndistance_backend=%s\ngraph_backend=%s\noutput_dir=%s\n' \
  "${DBSCAN_RUN_ID}" \
  "${DBSCAN_IMPLEMENTATION}" \
  "${DBSCAN_DISTANCE_BACKEND}" \
  "${DBSCAN_GRAPH_BACKEND}" \
  "${DBSCAN_OUTPUT_DIR}"

cluster_load_modules
cluster_activate_python
cluster_require_gpu_job
PYTHON_PATH="$(cluster_python)"
SOURCE_TREE_SHA256="$(
  "${PYTHON_PATH}" "${SCRIPT_DIR}/write_source_manifest.py" \
    --project-dir "${PROJECT_DIR}" \
    --output "${DBSCAN_OUTPUT_DIR}/source_manifest.json"
)"
[[ "${SOURCE_TREE_SHA256}" =~ ^[0-9a-f]{64}$ ]] ||
  cluster_die "invalid source tree digest: ${SOURCE_TREE_SHA256}"
printf 'source_tree_sha256=%s\n' "${SOURCE_TREE_SHA256}"

require_unchanged_source_tree() {
  local stage="$1"
  local observed
  observed="$(
    "${PYTHON_PATH}" "${SCRIPT_DIR}/write_source_manifest.py" \
      --project-dir "${PROJECT_DIR}" \
      --output "${DBSCAN_OUTPUT_DIR}/source_manifest_${stage}.json"
  )"
  [[ "${observed}" =~ ^[0-9a-f]{64}$ ]] ||
    cluster_die "invalid ${stage} source tree digest: ${observed}"
  [[ "${observed}" == "${SOURCE_TREE_SHA256}" ]] ||
    cluster_die \
      "source tree changed during the job: start=${SOURCE_TREE_SHA256} ${stage}=${observed}"
}

CUDA_ARCH="$(cluster_detect_cuda_arch)"
export CUDA_ARCH
export DBSCAN_CUDA_ARCH="${CUDA_ARCH}"

CHECK_REQUIRE_GPU=1 \
  CHECK_REQUIRE_NVCC=1 \
  CHECK_REQUIRE_PYTHON=1 \
  UFV_PURGE_MODULES=0 \
  bash "${SCRIPT_DIR}/check_cluster_environment.sh" |
  tee "${DBSCAN_OUTPUT_DIR}/environment.txt"

gpu_spec="${CUDA_VISIBLE_DEVICES:-${SLURM_JOB_GPUS:-}}"
GPU_LIST=()
[[ -n "${gpu_spec}" &&
   "${gpu_spec}" != "-1" &&
   "${gpu_spec}" != "NoDevFiles" ]] ||
  cluster_die \
    'Slurm did not expose CUDA_VISIBLE_DEVICES or SLURM_JOB_GPUS; refusing to use unallocated GPUs'
IFS=',' read -r -a GPU_CANDIDATES <<<"${gpu_spec}"
declare -A SEEN_GPUS=()
for gpu_id in "${GPU_CANDIDATES[@]}"; do
  gpu_id="${gpu_id//[[:space:]]/}"
  case "${gpu_id,,}" in
    -1|nodevfiles|all|none|void)
      cluster_die "invalid GPU identifier in Slurm allocation: '${gpu_id}'"
      ;;
  esac
  [[ -n "${gpu_id}" &&
     "${gpu_id}" =~ ^[A-Za-z0-9._:/-]+$ ]] ||
    cluster_die "invalid GPU identifier in Slurm allocation: '${gpu_id}'"
  [[ -z "${SEEN_GPUS[${gpu_id}]:-}" ]] ||
    cluster_die "duplicate GPU identifier in Slurm allocation: '${gpu_id}'"
  SEEN_GPUS["${gpu_id}"]=1
  GPU_LIST+=("${gpu_id}")
done
(( ${#GPU_LIST[@]} > 0 )) ||
  cluster_die 'Slurm allocated no visible GPU'

export DBSCAN_NUM_SHARDS="${DBSCAN_NUM_SHARDS:-${#GPU_LIST[@]}}"
[[ "${DBSCAN_NUM_SHARDS}" =~ ^[1-9][0-9]*$ ]] ||
  cluster_die 'DBSCAN_NUM_SHARDS must be a positive integer'
(( DBSCAN_NUM_SHARDS <= ${#GPU_LIST[@]} )) ||
  cluster_die \
    "DBSCAN_NUM_SHARDS=${DBSCAN_NUM_SHARDS} exceeds visible GPUs (${#GPU_LIST[@]}): ${GPU_LIST[*]}"

CPU_THREADS_TOTAL="${DBSCAN_CPU_THREADS_TOTAL:-${DBSCAN_CPU_THREADS:-${SLURM_CPUS_PER_TASK:-1}}}"
[[ "${CPU_THREADS_TOTAL}" =~ ^[1-9][0-9]*$ ]] ||
  cluster_die 'DBSCAN_CPU_THREADS_TOTAL must be a positive integer'
CPU_THREADS_PER_SHARD=$((CPU_THREADS_TOTAL / DBSCAN_NUM_SHARDS))
(( CPU_THREADS_PER_SHARD > 0 )) || CPU_THREADS_PER_SHARD=1
write_job_status 'RUNNING' 'running'

printf 'visible_gpus=%s\nnum_shards=%s\ncpu_threads_total=%s\ncpu_threads_per_shard=%s\ncuda_arch=%s\n' \
  "${GPU_LIST[*]}" \
  "${DBSCAN_NUM_SHARDS}" \
  "${CPU_THREADS_TOTAL}" \
  "${CPU_THREADS_PER_SHARD}" \
  "${CUDA_ARCH}"

if [[ "${DBSCAN_IMPLEMENTATION}" != "experimental" ]]; then
  BUILD_LOCK_FILE="${BUILD_DIR}/.cluster_build.lock"
  exec 8>"${BUILD_LOCK_FILE}"
  flock 8
  if [[ "${BENCHMARK_SKIP_BUILD:-0}" != "1" ]]; then
    CUML_BASED_BUILD_JOBS="${CUML_BASED_BUILD_JOBS:-${CPU_THREADS_TOTAL}}" \
      CUML_BASED_BUILD_LOCK_HELD=1 \
      UFV_PURGE_MODULES=0 \
      bash "${SCRIPT_DIR}/build_cluster_ufv.sh" |
      tee "${DBSCAN_OUTPUT_DIR}/build.log"
  fi

  BINARY="${CUML_BASED_BINARY:-${BUILD_DIR}/cuml_based_dbscan}"
  BINARY="$(absolute_from_project "${BINARY}")"
  if [[ ! -x "${BINARY}" &&
        -x "${BUILD_DIR}/${CMAKE_BUILD_TYPE:-Release}/cuml_based_dbscan" ]]; then
    BINARY="${BUILD_DIR}/${CMAKE_BUILD_TYPE:-Release}/cuml_based_dbscan"
  fi
  [[ -x "${BINARY}" ]] ||
    cluster_die "cuml_based_dbscan is not executable: ${BINARY}"

  # Never execute the shared build artifact directly. Another independent
  # run may legitimately rebuild that path while this benchmark is active.
  # Copy under the per-run lock while the shared build lock is still held.
  RUN_BINARY_DIR="${DBSCAN_OUTPUT_DIR}/bin"
  RUN_BINARY="${RUN_BINARY_DIR}/cuml_based_dbscan"
  RUN_BINARY_TEMP="${RUN_BINARY}.tmp.${SLURM_JOB_ID}"
  mkdir -p -- "${RUN_BINARY_DIR}"
  cp -- "${BINARY}" "${RUN_BINARY_TEMP}"
  chmod 0755 "${RUN_BINARY_TEMP}"
  mv -f -- "${RUN_BINARY_TEMP}" "${RUN_BINARY}"
  BINARY="${RUN_BINARY}"
  export CUML_BASED_BINARY="${BINARY}"
  flock -u 8
  exec 8>&-
fi

if [[ "${DBSCAN_PREFLIGHT}" == "1" &&
      "${DBSCAN_IMPLEMENTATION}" != "experimental" ]]; then
  PREFLIGHT_DIR="${DBSCAN_OUTPUT_DIR}/preflight/${SLURM_JOB_ID}"
  PREFLIGHT_GPU="${GPU_LIST[0]}"
  mkdir -p -- "${PREFLIGHT_DIR}"
  cluster_log \
    "running single-GPU smoke and validation preflight on allocated GPU ${PREFLIGHT_GPU}"

  (
    export CUDA_VISIBLE_DEVICES="${PREFLIGHT_GPU}"
    export UFV_PURGE_MODULES=0
    export SMOKE_SKIP_BUILD=1
    export SMOKE_SKIP_ENVIRONMENT_REPORT=1
    export SMOKE_WORK_DIR="${PREFLIGHT_DIR}/smoke"
    if [[ "${DBSCAN_SKIP_CUML}" == "0" ]]; then
      export SMOKE_REQUIRE_CUML=1
    else
      export SMOKE_REQUIRE_CUML=0
    fi
    bash "${SCRIPT_DIR}/run_smoke_test.sh"
  ) 2>&1 | tee "${PREFLIGHT_DIR}/smoke.log"

  if [[ "${DBSCAN_SKIP_CUML}" == "0" ]]; then
    CUDA_VISIBLE_DEVICES="${PREFLIGHT_GPU}" \
      "${PYTHON_PATH}" -c \
      'import cupy, cuml, sklearn; from cuml.cluster import DBSCAN; print("preflight dependencies:", cupy.__version__, getattr(cuml, "__version__", "unknown"), sklearn.__version__)'
  fi

  (
    export CUDA_VISIBLE_DEVICES="${PREFLIGHT_GPU}"
    export DBSCAN_MULTI_BIN="${BINARY}"
    export CUML_BASED_TEST_RESULTS_DIR="${PREFLIGHT_DIR}"
    cd -- "${PROJECT_DIR}"
    "${PYTHON_PATH}" -m pytest \
      -q \
      -o junit_family=xunit1 \
      --junitxml="${PREFLIGHT_DIR}/pytest.xml" \
      "${PROJECT_DIR}/tests" \
      "${PROJECT_DIR}/../tests"
  ) 2>&1 | tee "${PREFLIGHT_DIR}/pytest.log"
  "${PYTHON_PATH}" -c '
import sys
import xml.etree.ElementTree as ET

root = ET.parse(sys.argv[1]).getroot()
suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
tests = sum(int(suite.attrib.get("tests", "0")) for suite in suites)
skipped = sum(int(suite.attrib.get("skipped", "0")) for suite in suites)
if tests < 1:
    raise SystemExit("preflight pytest XML contains no tests")
if skipped:
    raise SystemExit(f"preflight is incomplete: {skipped} of {tests} tests skipped")
print(f"preflight pytest completeness: {tests} tests, 0 skipped")
' "${PREFLIGHT_DIR}/pytest.xml"
else
  cluster_log \
    "benchmark preflight skipped (DBSCAN_PREFLIGHT=${DBSCAN_PREFLIGHT}, implementation=${DBSCAN_IMPLEMENTATION})"
fi
require_unchanged_source_tree 'pre_workers'

for ((shard = 0; shard < DBSCAN_NUM_SHARDS; shard++)); do
  gpu_id="${GPU_LIST[$shard]}"
  printf 'starting shard=%s gpu=%s\n' "${shard}" "${gpu_id}"
  (
    unset SLURM_ARRAY_JOB_ID
    unset SLURM_ARRAY_TASK_ID
    export CUDA_VISIBLE_DEVICES="${gpu_id}"
    export DBSCAN_SHARD_INDEX="${shard}"
    export DBSCAN_CPU_THREADS="${CPU_THREADS_PER_SHARD}"
    bash "${WORKER_SCRIPT}"
  ) &
  PIDS+=("$!")
done

WORKER_STATUS=0
set +e
for shard in "${!PIDS[@]}"; do
  worker_pid="${PIDS[$shard]}"
  wait "${worker_pid}"
  shard_status=$?
  unset "PIDS[$shard]"
  printf 'shard=%s exit_status=%s\n' "${shard}" "${shard_status}"
  if (( shard_status != 0 && WORKER_STATUS == 0 )); then
    WORKER_STATUS="${shard_status}"
  fi
done
set -e
PIDS=()
require_unchanged_source_tree 'post_workers'

if (( WORKER_STATUS != 0 )); then
  cluster_die \
    "one or more benchmark shards failed; resubmit with DBSCAN_RUN_ID=${DBSCAN_RUN_ID} to resume"
fi

merge_args=(
  --implementation "${DBSCAN_IMPLEMENTATION}"
  --distance-backend "${DBSCAN_DISTANCE_BACKEND}"
  --graph-backend "${DBSCAN_GRAPH_BACKEND}"
  --output-dir "${DBSCAN_OUTPUT_DIR}"
  --num-shards "${DBSCAN_NUM_SHARDS}"
  --datasets "${DBSCAN_DATASETS}"
  --n-points "${DBSCAN_N_POINTS}"
  --repeticoes "${DBSCAN_REPETICOES}"
  --n-eps "${DBSCAN_N_EPS}"
  --n-minpts "${DBSCAN_N_MINPTS}"
  --seed "${DBSCAN_SEED}"
  --merge-only
)
[[ "${DBSCAN_SKIP_CUML}" == "1" ]] &&
  merge_args+=(--skip-cuml)
[[ "${DBSCAN_VALIDATE_KERNEL_OUTPUTS}" == "1" ]] &&
  merge_args+=(--validate-kernel-outputs)
if [[ "${DBSCAN_WARMUP_CUDA}" == "1" ]]; then
  merge_args+=(--warmup-cuda)
else
  merge_args+=(--no-warmup-cuda)
fi

cd -- "${CLUSTER_DIR}"
printf 'merge command:'
printf ' %q' "${PYTHON_PATH}" "${RUNNER}" "${merge_args[@]}"
printf '\n'
"${PYTHON_PATH}" "${RUNNER}" "${merge_args[@]}" 2>&1 |
  tee "${LOG_DIR}/${SLURM_JOB_ID}_merge.log"

printf 'final outputs:\n'
find "${DBSCAN_OUTPUT_DIR}" -maxdepth 1 -type f -print | sort
cluster_log "complete benchmark outputs: ${DBSCAN_OUTPUT_DIR}"
