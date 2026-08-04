#!/usr/bin/env bash
#SBATCH --job-name=cuml-dbscan-smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
#
# Supply --cpus-per-task, --mem, --time and any site-specific
# --partition/--account/--qos values on the sbatch command line. Slurm does not
# expand shell variables in #SBATCH directives.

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
    if [[ -f "${candidate}/CMakeLists.txt" && -f "${candidate}/scripts/run_smoke_test.sh" ]]; then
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
LOG_DIR="${CUML_BASED_LOGS_DIR:-${PROJECT_DIR}/logs}/smoke"
RESULT_DIR="${CUML_BASED_RESULTS_DIR:-${PROJECT_DIR}/results}/smoke/${RUN_ID}"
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

cd -- "${PROJECT_DIR}"
export SMOKE_WORK_DIR="${RESULT_DIR}"
export SMOKE_REQUIRE_CUML="${SMOKE_REQUIRE_CUML:-1}"

bash "${PROJECT_DIR}/scripts/run_smoke_test.sh"
SOURCE_TREE_SHA256="$(
  sed -n \
    's/^[[:space:]]*"source_tree_sha256":[[:space:]]*"\([0-9a-f]\{64\}\)",\{0,1\}[[:space:]]*$/\1/p' \
    "${RESULT_DIR}/source_manifest.json"
)"
[[ "${SOURCE_TREE_SHA256}" =~ ^[0-9a-f]{64}$ ]] || {
  printf 'ERROR: smoke source manifest does not contain a valid tree digest\n' >&2
  exit 2
}
