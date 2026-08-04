#!/usr/bin/env bash
#SBATCH --job-name=sscad-dbscan-backend-ab
#SBATCH --partition=scientific
#SBATCH --account=scientific
#SBATCH --qos=scientific-qos
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
#
# Controlled graph-backend A/B on one allocated GPU. The executable, datasets,
# N, seed and job allocation stay fixed while five arms run serially:
# auto, packed, CSR, streaming, and CSR with the tiled distance backend.

set -Eeuo pipefail

[[ -n "${SLURM_JOB_ID:-}" ]] || {
  printf 'ERROR: submit this file with sbatch; do not run it on the login node.\n' >&2
  exit 2
}
[[ -z "${SLURM_ARRAY_TASK_ID:-}" ]] || {
  printf 'ERROR: submit_backend_ab.sbatch must not be submitted with --array.\n' >&2
  exit 2
}

resolve_project_dir() {
  # Slurm executes a private spool copy, so BASH_SOURCE[0] is not the source
  # checkout. Resolve the repository from the submission directory instead.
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
WORKER_SCRIPT="${SCRIPT_DIR}/submit_benchmark.sbatch"

# shellcheck source=_cluster_common.sh
source "${SCRIPT_DIR}/_cluster_common.sh"

[[ -f "${WORKER_SCRIPT}" ]] ||
  cluster_die "benchmark worker not found: ${WORKER_SCRIPT}"

AB_RUN_ID="${DBSCAN_AB_RUN_ID:-backend_ab_11cases}"
AB_REPETITIONS="${DBSCAN_AB_REPETICOES:-5}"
AB_SKIP_CUML="${DBSCAN_AB_SKIP_CUML:-0}"
AB_PREFLIGHT="${DBSCAN_AB_PREFLIGHT:-1}"
AB_REQUIRE_A100="${DBSCAN_AB_REQUIRE_A100:-1}"
AB_MAX_GRAPH_MBYTES="${DBSCAN_AB_MAX_GRAPH_MBYTES:-12288}"
AB_TIMEOUT_KERNEL_S="${DBSCAN_AB_TIMEOUT_KERNEL_S:-7200}"
AB_DATASETS='dense_blobs_12d,dense_blobs_14d,dense_blobs_16d,moons_10d,moons_12d,moons_14d,moons_16d,rings_10d,rings_12d,rings_14d,rings_16d'
AB_N_POINTS=16000
AB_N_EPS=3
AB_N_MINPTS=4
AB_SEED=42

# Keep this order fixed and record it in ab_manifest.json. It makes reruns and
# comparisons deterministic; every arm uses the same process allocation/GPU.
ARM_NAMES=(auto packed csr streaming csr_tiled)
ARM_LABELS=(auto packed csr streaming 'csr+tiled')
ARM_GRAPH_BACKENDS=(auto packed csr streaming csr)
ARM_DISTANCE_BACKENDS=(auto auto auto auto tiled)
AB_ARMS_SPEC='auto:auto:auto,packed:packed:auto,csr:csr:auto,streaming:streaming:auto,csr_tiled:csr:tiled'

[[ "${AB_RUN_ID}" =~ ^[A-Za-z0-9._-]+$ ]] ||
  cluster_die \
    'DBSCAN_AB_RUN_ID may contain only letters, digits, dot, underscore, and hyphen'
[[ "${AB_REPETITIONS}" =~ ^[1-9][0-9]*$ ]] ||
  cluster_die 'DBSCAN_AB_REPETICOES must be a positive integer'
[[ "${AB_MAX_GRAPH_MBYTES}" =~ ^[1-9][0-9]*$ ]] ||
  cluster_die 'DBSCAN_AB_MAX_GRAPH_MBYTES must be a positive integer'
[[ "${AB_TIMEOUT_KERNEL_S}" =~ ^[1-9][0-9]*$ ]] ||
  cluster_die 'DBSCAN_AB_TIMEOUT_KERNEL_S must be a positive integer'
for boolean_name in AB_SKIP_CUML AB_PREFLIGHT AB_REQUIRE_A100; do
  case "${!boolean_name}" in
    0|1) ;;
    *) cluster_die "${boolean_name} must be 0 or 1" ;;
  esac
done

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
AB_OUTPUT_DIR="$(
  absolute_from_project \
    "${DBSCAN_AB_OUTPUT_DIR:-${RESULT_ROOT}/benchmark/backend_ab/${AB_RUN_ID}}"
)"
AB_LOG_DIR="$(
  absolute_from_project \
    "${DBSCAN_AB_LOG_DIR:-${LOG_ROOT}/benchmark/backend_ab/${AB_RUN_ID}}"
)"
STATUS_FILE="${AB_OUTPUT_DIR}/job_status.txt"
MANIFEST_FILE="${AB_OUTPUT_DIR}/ab_manifest.json"
SOURCE_TREE_SHA256='unset'
GPU_NAME='unset'
CURRENT_ARM='setup'
COMPLETED_ARMS=0
TOTAL_ARMS="${#ARM_NAMES[@]}"

mkdir -p -- "${AB_OUTPUT_DIR}" "${AB_LOG_DIR}" "${BUILD_DIR}"
command -v flock >/dev/null 2>&1 ||
  cluster_die 'flock is required to protect a resumable A/B run'
exec 9>"${AB_OUTPUT_DIR}/.submission.lock"
flock -n 9 ||
  cluster_die \
    "another job is already writing DBSCAN_AB_RUN_ID=${AB_RUN_ID}; choose another run ID or wait"

write_job_status() {
  local state="$1"
  local exit_status="$2"
  local temporary="${STATUS_FILE}.tmp.${SLURM_JOB_ID}"

  printf 'state=%s\nexit_status=%s\nupdated_at=%s\njob_id=%s\nrun_id=%s\ngpu_name=%s\ncurrent_arm=%s\ncompleted_arms=%s\ntotal_arms=%s\nrepetitions=%s\nsource_tree_sha256=%s\n' \
    "${state}" \
    "${exit_status}" \
    "$(date --iso-8601=seconds 2>/dev/null || date)" \
    "${SLURM_JOB_ID}" \
    "${AB_RUN_ID}" \
    "${GPU_NAME}" \
    "${CURRENT_ARM}" \
    "${COMPLETED_ARMS}" \
    "${TOTAL_ARMS}" \
    "${AB_REPETITIONS}" \
    "${SOURCE_TREE_SHA256}" >"${temporary}"
  mv -f -- "${temporary}" "${STATUS_FILE}"
}

finish_job() {
  local status=$?
  local state='FAILED'

  trap - EXIT INT TERM
  (( status == 0 )) && state='COMPLETED'
  write_job_status "${state}" "${status}"
  exit "${status}"
}
trap finish_job EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
write_job_status 'RUNNING' 'running'

exec > >(tee -a "${AB_LOG_DIR}/${SLURM_JOB_ID}.log") 2>&1

printf 'job_id=%s\nnode_list=%s\nsubmit_dir=%s\nproject_dir=%s\n' \
  "${SLURM_JOB_ID}" \
  "${SLURM_NODELIST:-unset}" \
  "${SLURM_SUBMIT_DIR:-unset}" \
  "${PROJECT_DIR}"
printf 'run_id=%s\nrepetitions=%s\ndatasets=%s\nN=%s\noutput_dir=%s\n' \
  "${AB_RUN_ID}" \
  "${AB_REPETITIONS}" \
  "${AB_DATASETS}" \
  "${AB_N_POINTS}" \
  "${AB_OUTPUT_DIR}"

cluster_load_modules
cluster_activate_python
cluster_configure_cpu_threads

gpu_spec="${CUDA_VISIBLE_DEVICES:-${SLURM_JOB_GPUS:-}}"
[[ -n "${gpu_spec}" &&
   "${gpu_spec}" != '-1' &&
   "${gpu_spec}" != 'NoDevFiles' ]] ||
  cluster_die \
    'Slurm did not expose CUDA_VISIBLE_DEVICES or SLURM_JOB_GPUS; refusing to use an unallocated GPU'
IFS=',' read -r -a GPU_CANDIDATES <<<"${gpu_spec}"
(( ${#GPU_CANDIDATES[@]} == 1 )) ||
  cluster_die \
    "the controlled A/B requires exactly one visible GPU, got ${#GPU_CANDIDATES[@]}: ${gpu_spec}"
GPU_ID="${GPU_CANDIDATES[0]//[[:space:]]/}"
[[ -n "${GPU_ID}" && "${GPU_ID}" =~ ^[A-Za-z0-9._:/-]+$ ]] ||
  cluster_die "invalid allocated GPU identifier: '${GPU_ID}'"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"

cluster_require_gpu_job
PYTHON_PATH="$(cluster_python)"
GPU_NAME="$(
  "${PYTHON_PATH}" -c \
    'import cupy as cp; value=cp.cuda.runtime.getDeviceProperties(0)["name"]; print(value.decode() if isinstance(value, bytes) else value)'
)"
[[ -n "${GPU_NAME}" ]] || cluster_die 'CuPy returned an empty GPU name'
if [[ "${AB_REQUIRE_A100}" == '1' && "${GPU_NAME}" != *A100* ]]; then
  cluster_die \
    "the controlled experiment requires an A100, but the allocated GPU is ${GPU_NAME}; set DBSCAN_AB_REQUIRE_A100=0 only for a separately labeled experiment"
fi
printf 'visible_gpu=%s\ngpu_name=%s\n' "${GPU_ID}" "${GPU_NAME}"
write_job_status 'RUNNING' 'running'

SOURCE_TREE_SHA256="$(
  "${PYTHON_PATH}" "${SCRIPT_DIR}/write_source_manifest.py" \
    --project-dir "${PROJECT_DIR}" \
    --output "${AB_OUTPUT_DIR}/source_manifest.json"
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
      --output "${AB_OUTPUT_DIR}/source_manifest_${stage}.json"
  )"
  [[ "${observed}" =~ ^[0-9a-f]{64}$ ]] ||
    cluster_die "invalid ${stage} source tree digest: ${observed}"
  [[ "${observed}" == "${SOURCE_TREE_SHA256}" ]] ||
    cluster_die \
      "source tree changed during the A/B job: start=${SOURCE_TREE_SHA256} ${stage}=${observed}"
}

CUDA_ARCH="$(cluster_detect_cuda_arch)"
export CUDA_ARCH
export DBSCAN_CUDA_ARCH="${CUDA_ARCH}"

CHECK_REQUIRE_GPU=1 \
  CHECK_REQUIRE_NVCC=1 \
  CHECK_REQUIRE_PYTHON=1 \
  UFV_PURGE_MODULES=0 \
  bash "${SCRIPT_DIR}/check_cluster_environment.sh" |
  tee "${AB_OUTPUT_DIR}/environment.txt"

exec 8>"${BUILD_DIR}/.cluster_build.lock"
flock 8
if [[ "${BENCHMARK_SKIP_BUILD:-0}" != '1' ]]; then
  CUML_BASED_BUILD_DIR="${BUILD_DIR}" \
    CUML_BASED_BUILD_JOBS="${CUML_BASED_BUILD_JOBS:-${SLURM_CPUS_PER_TASK:-1}}" \
    CUML_BASED_BUILD_LOCK_HELD=1 \
    CUML_BASED_BUILD_TARGET=cuml_based_dbscan \
    UFV_PURGE_MODULES=0 \
    bash "${SCRIPT_DIR}/build_cluster_ufv.sh" |
    tee "${AB_OUTPUT_DIR}/build.log"
fi

BINARY="${CUML_BASED_BINARY:-${BUILD_DIR}/cuml_based_dbscan}"
BINARY="$(absolute_from_project "${BINARY}")"
if [[ ! -x "${BINARY}" &&
      -x "${BUILD_DIR}/${CMAKE_BUILD_TYPE:-Release}/cuml_based_dbscan" ]]; then
  BINARY="${BUILD_DIR}/${CMAKE_BUILD_TYPE:-Release}/cuml_based_dbscan"
fi
[[ -x "${BINARY}" ]] ||
  cluster_die "cuml_based_dbscan is not executable: ${BINARY}"

RUN_BINARY_DIR="${AB_OUTPUT_DIR}/bin"
RUN_BINARY="${RUN_BINARY_DIR}/cuml_based_dbscan"
RUN_BINARY_TEMP="${RUN_BINARY}.tmp.${SLURM_JOB_ID}"
mkdir -p -- "${RUN_BINARY_DIR}"
cp -- "${BINARY}" "${RUN_BINARY_TEMP}"
chmod 0755 "${RUN_BINARY_TEMP}"
mv -f -- "${RUN_BINARY_TEMP}" "${RUN_BINARY}"
BINARY="${RUN_BINARY}"
flock -u 8
exec 8>&-

write_ab_manifest() {
  local manifest_state="$1"

  AB_MANIFEST_PATH="${MANIFEST_FILE}" \
  AB_MANIFEST_STATE="${manifest_state}" \
  AB_MANIFEST_RUN_ID="${AB_RUN_ID}" \
  AB_MANIFEST_JOB_ID="${SLURM_JOB_ID}" \
  AB_MANIFEST_SOURCE_SHA="${SOURCE_TREE_SHA256}" \
  AB_MANIFEST_BINARY="${BINARY}" \
  AB_MANIFEST_GPU="${GPU_NAME}" \
  AB_MANIFEST_DATASETS="${AB_DATASETS}" \
  AB_MANIFEST_N_POINTS="${AB_N_POINTS}" \
  AB_MANIFEST_REPETITIONS="${AB_REPETITIONS}" \
  AB_MANIFEST_N_EPS="${AB_N_EPS}" \
  AB_MANIFEST_N_MINPTS="${AB_N_MINPTS}" \
  AB_MANIFEST_SEED="${AB_SEED}" \
  AB_MANIFEST_SKIP_CUML="${AB_SKIP_CUML}" \
  AB_MANIFEST_PREFLIGHT="${AB_PREFLIGHT}" \
  AB_MANIFEST_MAX_GRAPH_MBYTES="${AB_MAX_GRAPH_MBYTES}" \
  AB_MANIFEST_ARMS="${AB_ARMS_SPEC}" \
    "${PYTHON_PATH}" - <<'PY'
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


output = Path(os.environ["AB_MANIFEST_PATH"])
binary = Path(os.environ["AB_MANIFEST_BINARY"])
arms = []
for index, specification in enumerate(os.environ["AB_MANIFEST_ARMS"].split(",")):
    name, graph_backend, distance_backend = specification.split(":")
    arms.append(
        {
            "index": index,
            "name": name,
            "label": "csr+tiled" if name == "csr_tiled" else name,
            "graph_backend": graph_backend,
            "distance_backend": distance_backend,
            "result_directory": f"arms/{name}",
        }
    )

manifest = {
    "schema": 1,
    "state": os.environ["AB_MANIFEST_STATE"],
    "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    "run_id": os.environ["AB_MANIFEST_RUN_ID"],
    "slurm_job_id": os.environ["AB_MANIFEST_JOB_ID"],
    "source_tree_sha256": os.environ["AB_MANIFEST_SOURCE_SHA"],
    "binary": str(binary),
    "binary_sha256": sha256(binary),
    "gpu_name": os.environ["AB_MANIFEST_GPU"],
    "controlled_variables": {
        "datasets": os.environ["AB_MANIFEST_DATASETS"].split(","),
        "n_points": int(os.environ["AB_MANIFEST_N_POINTS"]),
        "repetitions": int(os.environ["AB_MANIFEST_REPETITIONS"]),
        "n_eps": int(os.environ["AB_MANIFEST_N_EPS"]),
        "n_minpts": int(os.environ["AB_MANIFEST_N_MINPTS"]),
        "seed": int(os.environ["AB_MANIFEST_SEED"]),
        "warmup_cuda": True,
        "validate_kernel_outputs": True,
        "retain_kernel_output_mode": "multi_minpts",
        "max_graph_mbytes": int(os.environ["AB_MANIFEST_MAX_GRAPH_MBYTES"]),
        "cuml_baseline": os.environ["AB_MANIFEST_SKIP_CUML"] == "0",
        "preflight": os.environ["AB_MANIFEST_PREFLIGHT"] == "1",
    },
    "arms": arms,
}
temporary = output.with_name(f".{output.name}.tmp.{os.getpid()}")
temporary.write_text(
    json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
)
temporary.replace(output)
PY
}

write_ab_manifest 'PLANNED'

if [[ "${AB_PREFLIGHT}" == '1' ]]; then
  CURRENT_ARM='preflight'
  write_job_status 'RUNNING' 'running'
  PREFLIGHT_DIR="${AB_OUTPUT_DIR}/preflight/${SLURM_JOB_ID}"
  mkdir -p -- "${PREFLIGHT_DIR}"
  cluster_log 'running smoke and complete pytest preflight before the A/B arms'

  (
    export CUDA_VISIBLE_DEVICES="${GPU_ID}"
    export CUML_BASED_BINARY="${BINARY}"
    export UFV_PURGE_MODULES=0
    export SMOKE_SKIP_BUILD=1
    export SMOKE_SKIP_ENVIRONMENT_REPORT=1
    export SMOKE_WORK_DIR="${PREFLIGHT_DIR}/smoke"
    if [[ "${AB_SKIP_CUML}" == '0' ]]; then
      export SMOKE_REQUIRE_CUML=1
    else
      export SMOKE_REQUIRE_CUML=0
    fi
    bash "${SCRIPT_DIR}/run_smoke_test.sh"
  ) 2>&1 | tee "${PREFLIGHT_DIR}/smoke.log"

  (
    export CUDA_VISIBLE_DEVICES="${GPU_ID}"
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
  "${PYTHON_PATH}" - "${PREFLIGHT_DIR}/pytest.xml" <<'PY'
import sys
import xml.etree.ElementTree as ET

root = ET.parse(sys.argv[1]).getroot()
suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
tests = sum(int(suite.attrib.get("tests", "0")) for suite in suites)
skipped = sum(int(suite.attrib.get("skipped", "0")) for suite in suites)
failures = sum(int(suite.attrib.get("failures", "0")) for suite in suites)
errors = sum(int(suite.attrib.get("errors", "0")) for suite in suites)
if tests < 1:
    raise SystemExit("preflight pytest XML contains no tests")
if skipped or failures or errors:
    raise SystemExit(
        f"preflight is incomplete: tests={tests} skipped={skipped} "
        f"failures={failures} errors={errors}"
    )
print(f"preflight pytest completeness: {tests} tests, 0 skipped/failures/errors")
PY
else
  cluster_log 'A/B preflight skipped explicitly with DBSCAN_AB_PREFLIGHT=0'
fi
require_unchanged_source_tree 'pre_arms'

validate_arm() {
  local arm_name="$1"
  local graph_backend="$2"
  local distance_backend="$3"
  local arm_csv="${AB_OUTPUT_DIR}/arms/${arm_name}/resultados_brutos_cuml_justo.csv"

  AB_VALIDATE_CSV="${arm_csv}" \
  AB_VALIDATE_DATASETS="${AB_DATASETS}" \
  AB_VALIDATE_REPETITIONS="${AB_REPETITIONS}" \
  AB_VALIDATE_N="${AB_N_POINTS}" \
  AB_VALIDATE_GRAPH="${graph_backend}" \
  AB_VALIDATE_DISTANCE="${distance_backend}" \
  AB_VALIDATE_SKIP_CUML="${AB_SKIP_CUML}" \
  AB_VALIDATE_OUTPUT_DIR="${AB_OUTPUT_DIR}/arms/${arm_name}" \
  AB_VALIDATE_N_MINPTS="${AB_N_MINPTS}" \
    "${PYTHON_PATH}" - <<'PY'
from __future__ import annotations

import csv
import os
from pathlib import Path

csv_path = Path(os.environ["AB_VALIDATE_CSV"])
if not csv_path.is_file():
    raise SystemExit(f"missing A/B arm CSV: {csv_path}")
datasets = os.environ["AB_VALIDATE_DATASETS"].split(",")
repetitions = int(os.environ["AB_VALIDATE_REPETITIONS"])
n_points = int(os.environ["AB_VALIDATE_N"])
n_minpts = int(os.environ["AB_VALIDATE_N_MINPTS"])
expected = {
    (dataset, n_points, repetition)
    for dataset in datasets
    for repetition in range(repetitions)
}
with csv_path.open(newline="", encoding="utf-8") as stream:
    rows = list(csv.DictReader(stream))
observed = {
    (row["dataset"], int(row["N"]), int(row["repeticao"])) for row in rows
}
if len(rows) != len(expected) or observed != expected:
    missing = sorted(expected - observed)
    unexpected = sorted(observed - expected)
    raise SystemExit(
        f"invalid A/B arm coverage: rows={len(rows)} expected={len(expected)} "
        f"missing={missing[:5]} unexpected={unexpected[:5]}"
    )
if any((row.get("erro") or "").strip() for row in rows):
    raise SystemExit("A/B arm contains one or more rows with erro")

graph = os.environ["AB_VALIDATE_GRAPH"]
distance = os.environ["AB_VALIDATE_DISTANCE"]
for row in rows:
    if row.get("implementation") != "cuml_based":
        raise SystemExit("A/B arm did not run implementation=cuml_based")
    if row.get("graph_backend_requested") != graph:
        raise SystemExit("graph_backend_requested differs from the arm contract")
    if row.get("distance_backend_requested") != distance:
        raise SystemExit("distance_backend_requested differs from the arm contract")
    for mode in ("multi_eps", "multi_minpts", "multi_both"):
        if graph != "auto" and row.get(f"graph_backend_resolved_{mode}") != graph:
            raise SystemExit(f"forced graph backend did not resolve to {graph} in {mode}")
        if distance != "auto" and row.get(f"distance_backend_resolved_{mode}") != distance:
            raise SystemExit(
                f"forced distance backend did not resolve to {distance} in {mode}"
            )
    if os.environ["AB_VALIDATE_SKIP_CUML"] == "0":
        if row.get("cuml_available", "").lower() != "true":
            raise SystemExit("cuML baseline was requested but is unavailable")
        if not (row.get("tempo_cuml_multi_minpts_ms") or "").strip():
            raise SystemExit("cuML multi-minPts timing is missing")

data_dir = Path(os.environ["AB_VALIDATE_OUTPUT_DIR"]) / "work" / "shard_0" / "data"
expected_output_bytes = n_minpts * n_points * 4
for dataset, _, repetition in sorted(expected):
    tag = f"{dataset}_{n_points}_{repetition}_cuml_based_multi_minpts"
    for output_kind in ("labels", "core"):
        output_path = data_dir / f"{output_kind}_{tag}.bin"
        if not output_path.is_file():
            raise SystemExit(
                f"missing retained multi_minpts {output_kind}: {output_path}; "
                "resubmit the same DBSCAN_AB_RUN_ID after confirming "
                "DBSCAN_RETAIN_KERNEL_OUTPUT_MODE=multi_minpts"
            )
        actual_bytes = output_path.stat().st_size
        if actual_bytes != expected_output_bytes:
            raise SystemExit(
                f"invalid retained multi_minpts {output_kind} size: "
                f"{output_path} has {actual_bytes} bytes, "
                f"expected {expected_output_bytes}; resubmit the same "
                "DBSCAN_AB_RUN_ID so the incomplete checkpoint is recomputed"
            )
print(f"validated A/B arm: {csv_path} ({len(rows)} rows, no errors)")
PY
}

for arm_index in "${!ARM_NAMES[@]}"; do
  arm_name="${ARM_NAMES[$arm_index]}"
  arm_label="${ARM_LABELS[$arm_index]}"
  graph_backend="${ARM_GRAPH_BACKENDS[$arm_index]}"
  distance_backend="${ARM_DISTANCE_BACKENDS[$arm_index]}"
  arm_output_dir="${AB_OUTPUT_DIR}/arms/${arm_name}"

  CURRENT_ARM="${arm_label}"
  write_job_status 'RUNNING' 'running'
  printf '\n=== A/B arm %s/%s: %s (graph=%s distance=%s) ===\n' \
    "$((arm_index + 1))" \
    "${TOTAL_ARMS}" \
    "${arm_label}" \
    "${graph_backend}" \
    "${distance_backend}"

  (
    unset SLURM_ARRAY_JOB_ID
    unset SLURM_ARRAY_TASK_ID
    export CUDA_VISIBLE_DEVICES="${GPU_ID}"
    export UFV_PURGE_MODULES=0
    export CUML_BASED_ROOT_OVERRIDE="${PROJECT_DIR}"
    export CUML_BASED_BINARY="${BINARY}"
    export CUML_BASED_BUILD_DIR="${BUILD_DIR}"
    export CUML_BASED_RESULTS_DIR="${AB_OUTPUT_DIR}/arms"
    export CUML_BASED_LOGS_DIR="${AB_LOG_DIR}/arms"
    export DBSCAN_RUN_ID="${AB_RUN_ID}_${arm_name}"
    export DBSCAN_OUTPUT_DIR="${arm_output_dir}"
    export DBSCAN_WORK_DIR="${arm_output_dir}/work"
    export DBSCAN_NUM_SHARDS=1
    export DBSCAN_SHARD_INDEX=0
    export DBSCAN_IMPLEMENTATION=cuml_based
    export DBSCAN_GRAPH_BACKEND="${graph_backend}"
    export DBSCAN_DISTANCE_BACKEND="${distance_backend}"
    export DBSCAN_DATASETS="${AB_DATASETS}"
    export DBSCAN_N_POINTS="${AB_N_POINTS}"
    export DBSCAN_REPETICOES="${AB_REPETITIONS}"
    export DBSCAN_N_EPS="${AB_N_EPS}"
    export DBSCAN_N_MINPTS="${AB_N_MINPTS}"
    export DBSCAN_SEED="${AB_SEED}"
    export DBSCAN_TIMEOUT_KERNEL_S="${AB_TIMEOUT_KERNEL_S}"
    export DBSCAN_MAX_GRAPH_MBYTES="${AB_MAX_GRAPH_MBYTES}"
    export DBSCAN_SKIP_CUML="${AB_SKIP_CUML}"
    export DBSCAN_WARMUP_CUDA=1
    export DBSCAN_VALIDATE_KERNEL_OUTPUTS=1
    export DBSCAN_RETAIN_KERNEL_OUTPUT_MODE=multi_minpts
    export DBSCAN_NO_RESUME=0
    export DBSCAN_NO_COMPILE=1
    export DBSCAN_CPU_THREADS="${SLURM_CPUS_PER_TASK:-1}"
    export BENCHMARK_BUILD_IF_MISSING=0
    export DBSCAN_EXTRA_ARGS=''
    export DBSCAN_OUTPUT_SUFFIX=''
    bash "${WORKER_SCRIPT}"
  )

  validate_arm "${arm_name}" "${graph_backend}" "${distance_backend}"
  COMPLETED_ARMS=$((COMPLETED_ARMS + 1))
  write_job_status 'RUNNING' 'running'
done

require_unchanged_source_tree 'post_arms'

AB_COMBINE_ROOT="${AB_OUTPUT_DIR}" \
AB_COMBINE_ARMS="${AB_ARMS_SPEC}" \
AB_COMBINE_DATASETS="${AB_DATASETS}" \
AB_COMBINE_REPETITIONS="${AB_REPETITIONS}" \
  "${PYTHON_PATH}" - <<'PY'
from __future__ import annotations

import csv
import math
import os
import statistics
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

root = Path(os.environ["AB_COMBINE_ROOT"])
arm_specs = []
for specification in os.environ["AB_COMBINE_ARMS"].split(","):
    name, graph_backend, distance_backend = specification.split(":")
    arm_specs.append((name, graph_backend, distance_backend))
datasets = os.environ["AB_COMBINE_DATASETS"].split(",")
repetitions = int(os.environ["AB_COMBINE_REPETITIONS"])

annotated_rows: list[dict[str, str]] = []
source_fields: list[str] | None = None
for name, graph_backend, distance_backend in arm_specs:
    path = root / "arms" / name / "resultados_brutos_cuml_justo.csv"
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise SystemExit(f"A/B arm has no CSV header: {path}")
        if source_fields is None:
            source_fields = list(reader.fieldnames)
        elif list(reader.fieldnames) != source_fields:
            raise SystemExit(f"A/B arm CSV schema differs: {path}")
        for row in reader:
            annotated_rows.append(
                {
                    "ab_arm": name,
                    "ab_arm_label": "csr+tiled" if name == "csr_tiled" else name,
                    "ab_graph_backend": graph_backend,
                    "ab_distance_backend": distance_backend,
                    **row,
                }
            )

assert source_fields is not None
expected_rows = len(arm_specs) * len(datasets) * repetitions
if len(annotated_rows) != expected_rows:
    raise SystemExit(
        f"combined A/B row count is {len(annotated_rows)}, expected {expected_rows}"
    )
gpu_identities = {row.get("gpu_identity", "") for row in annotated_rows}
if len(gpu_identities) != 1 or "" in gpu_identities:
    raise SystemExit("A/B arms do not contain one common non-empty GPU identity")
controlled_fields = (
    "D",
    "N",
    "seed",
    "warmup_cuda",
    "n_eps",
    "n_minpts",
    "n_config_grid",
    "eps_values",
    "minpts_values",
)
for dataset in datasets:
    for repetition in range(repetitions):
        case_rows = [
            row
            for row in annotated_rows
            if row["dataset"] == dataset
            and int(row["repeticao"]) == repetition
        ]
        signatures = {
            tuple(row.get(field, "") for field in controlled_fields)
            for row in case_rows
        }
        if len(case_rows) != len(arm_specs) or len(signatures) != 1:
            raise SystemExit(
                f"controlled inputs differ across arms for "
                f"dataset={dataset} repetition={repetition}"
            )

combined_path = root / "resultados_brutos_backend_ab.csv"
correctness_path = root / "corretude_backend_ab.csv"
summary_path = root / "resultados_resumo_backend_ab.csv"
combined_tmp = combined_path.with_name(f".{combined_path.name}.tmp.{os.getpid()}")
correctness_tmp = correctness_path.with_name(
    f".{correctness_path.name}.tmp.{os.getpid()}"
)
summary_tmp = summary_path.with_name(f".{summary_path.name}.tmp.{os.getpid()}")
# A failed prior combine may have published the raw CSV before semantic
# validation. Remove only these derived publications under the locked run root;
# arm checkpoints remain untouched and resumable.
for published_path in (combined_path, correctness_path, summary_path):
    published_path.unlink(missing_ok=True)
fieldnames = [
    "ab_arm",
    "ab_arm_label",
    "ab_graph_backend",
    "ab_distance_backend",
    *source_fields,
]

# With explicit retention enabled, the runner keeps only the multi-minPts
# labels/core masks under each isolated work directory. Validate every path and
# exact int32 size before reading it or publishing any derived result. Cluster
# IDs may differ, so partition equivalence is measured by ARI/AMI while core
# masks must match exactly.
correctness_fields = [
    "reference_arm",
    "candidate_arm",
    "dataset",
    "repetition",
    "config_index",
    "ari",
    "ami",
    "labels_exact",
    "core_equal",
]
correctness_rows = []
n_points = int(annotated_rows[0]["N"])
n_minpts = int(annotated_rows[0]["n_minpts"])
reference_arm = "auto"


def load_retained_output(
    path: Path,
    *,
    expected_values: int,
    arm: str,
    dataset: str,
    repetition: int,
    output_kind: str,
) -> np.ndarray:
    expected_bytes = expected_values * np.dtype(np.int32).itemsize
    if not path.is_file():
        raise SystemExit(
            f"missing retained multi_minpts {output_kind}: {path}; "
            f"arm={arm} dataset={dataset} repetition={repetition}. "
            "No combined result was published. Resubmit the same "
            "DBSCAN_AB_RUN_ID after confirming "
            "DBSCAN_RETAIN_KERNEL_OUTPUT_MODE=multi_minpts; the runner must "
            "recompute checkpoints whose retained outputs are absent."
        )
    actual_bytes = path.stat().st_size
    if actual_bytes != expected_bytes:
        raise SystemExit(
            f"invalid retained multi_minpts {output_kind} size: {path} has "
            f"{actual_bytes} bytes, expected {expected_bytes}; arm={arm} "
            f"dataset={dataset} repetition={repetition}. No combined result "
            "was published. Resubmit the same DBSCAN_AB_RUN_ID so the runner "
            "recomputes this incomplete checkpoint."
        )
    try:
        values = np.fromfile(path, dtype=np.int32)
    except OSError as exc:
        raise SystemExit(
            f"cannot read retained multi_minpts {output_kind}: {path}: {exc}; "
            "No combined result was published."
        ) from exc
    if values.size != expected_values:
        raise SystemExit(
            f"retained multi_minpts {output_kind} changed while being read: "
            f"{path} has {values.size} int32 values, expected "
            f"{expected_values}; no combined result was published."
        )
    return values


for dataset in datasets:
    for repetition in range(repetitions):
        tag = f"{dataset}_{n_points}_{repetition}_cuml_based_multi_minpts"
        reference_data = root / "arms" / reference_arm / "work" / "shard_0" / "data"
        reference_labels_path = reference_data / f"labels_{tag}.bin"
        reference_core_path = reference_data / f"core_{tag}.bin"
        expected_values = n_minpts * n_points
        reference_labels = load_retained_output(
            reference_labels_path,
            expected_values=expected_values,
            arm=reference_arm,
            dataset=dataset,
            repetition=repetition,
            output_kind="labels",
        )
        reference_core = load_retained_output(
            reference_core_path,
            expected_values=expected_values,
            arm=reference_arm,
            dataset=dataset,
            repetition=repetition,
            output_kind="core",
        )
        reference_labels = reference_labels.reshape(n_minpts, n_points)
        reference_core = reference_core.reshape(n_minpts, n_points)

        for candidate_arm, _, _ in arm_specs:
            if candidate_arm == reference_arm:
                continue
            candidate_data = (
                root / "arms" / candidate_arm / "work" / "shard_0" / "data"
            )
            candidate_labels = load_retained_output(
                candidate_data / f"labels_{tag}.bin",
                expected_values=expected_values,
                arm=candidate_arm,
                dataset=dataset,
                repetition=repetition,
                output_kind="labels",
            )
            candidate_core = load_retained_output(
                candidate_data / f"core_{tag}.bin",
                expected_values=expected_values,
                arm=candidate_arm,
                dataset=dataset,
                repetition=repetition,
                output_kind="core",
            )
            candidate_labels = candidate_labels.reshape(n_minpts, n_points)
            candidate_core = candidate_core.reshape(n_minpts, n_points)
            for config_index in range(n_minpts):
                reference_partition = reference_labels[config_index]
                candidate_partition = candidate_labels[config_index]
                ari = float(
                    adjusted_rand_score(reference_partition, candidate_partition)
                )
                ami = float(
                    adjusted_mutual_info_score(
                        reference_partition, candidate_partition
                    )
                )
                labels_exact = bool(
                    np.array_equal(reference_partition, candidate_partition)
                )
                core_equal = bool(
                    np.array_equal(
                        reference_core[config_index], candidate_core[config_index]
                    )
                )
                correctness_rows.append(
                    {
                        "reference_arm": reference_arm,
                        "candidate_arm": candidate_arm,
                        "dataset": dataset,
                        "repetition": repetition,
                        "config_index": config_index,
                        "ari": ari,
                        "ami": ami,
                        "labels_exact": labels_exact,
                        "core_equal": core_equal,
                    }
                )
                if (
                    not math.isclose(ari, 1.0, rel_tol=0.0, abs_tol=1e-12)
                    or not math.isclose(ami, 1.0, rel_tol=0.0, abs_tol=1e-12)
                    or not core_equal
                ):
                    raise SystemExit(
                        f"semantic mismatch: arm={candidate_arm} dataset={dataset} "
                        f"repetition={repetition} config={config_index} "
                        f"ARI={ari} AMI={ami} core_equal={core_equal}"
                    )

def finite_values(rows: list[dict[str, str]], field: str) -> list[float]:
    values = []
    for row in rows:
        raw = (row.get(field) or "").strip()
        if not raw:
            continue
        value = float(raw)
        if math.isfinite(value):
            values.append(value)
    return values


summary_fields = [
    "ab_arm",
    "ab_arm_label",
    "ab_graph_backend",
    "ab_distance_backend",
    "dataset",
    "D",
    "N",
    "repetitions",
    "graph_backend_resolved_multi_minpts",
    "distance_backend_resolved_multi_minpts",
    "median_total_multi_minpts_ms",
    "median_neighborhood_multi_minpts_ms",
    "median_graph_or_union_multi_minpts_ms",
    "median_cuml_multi_minpts_ms",
    "speedup_cuml_over_sscad_multi_minpts",
]
summary_rows = []
for name, graph_backend, distance_backend in arm_specs:
    for dataset in datasets:
        rows = [
            row
            for row in annotated_rows
            if row["ab_arm"] == name and row["dataset"] == dataset
        ]
        if len(rows) != repetitions:
            raise SystemExit(
                f"summary coverage mismatch for arm={name} dataset={dataset}: "
                f"{len(rows)} rows"
            )
        totals = finite_values(rows, "tempo_cuml_based_multi_minpts_ms")
        neighborhoods = finite_values(
            rows, "tempo_cuml_based_multi_minpts_neighborhood_ms"
        )
        graphs = finite_values(
            rows, "tempo_cuml_based_multi_minpts_graph_or_union_ms"
        )
        cuml = finite_values(rows, "tempo_cuml_multi_minpts_ms")
        if len(totals) != repetitions or len(neighborhoods) != repetitions:
            raise SystemExit(
                f"missing SSCAD timings for arm={name} dataset={dataset}"
            )
        median_total = statistics.median(totals)
        median_cuml = statistics.median(cuml) if cuml else None
        summary_rows.append(
            {
                "ab_arm": name,
                "ab_arm_label": "csr+tiled" if name == "csr_tiled" else name,
                "ab_graph_backend": graph_backend,
                "ab_distance_backend": distance_backend,
                "dataset": dataset,
                "D": rows[0]["D"],
                "N": rows[0]["N"],
                "repetitions": repetitions,
                "graph_backend_resolved_multi_minpts": ";".join(
                    sorted({row["graph_backend_resolved_multi_minpts"] for row in rows})
                ),
                "distance_backend_resolved_multi_minpts": ";".join(
                    sorted(
                        {row["distance_backend_resolved_multi_minpts"] for row in rows}
                    )
                ),
                "median_total_multi_minpts_ms": median_total,
                "median_neighborhood_multi_minpts_ms": statistics.median(
                    neighborhoods
                ),
                "median_graph_or_union_multi_minpts_ms": (
                    statistics.median(graphs) if graphs else ""
                ),
                "median_cuml_multi_minpts_ms": median_cuml if median_cuml else "",
                "speedup_cuml_over_sscad_multi_minpts": (
                    median_cuml / median_total if median_cuml else ""
                ),
            }
        )

with combined_tmp.open("w", newline="", encoding="utf-8") as stream:
    writer = csv.DictWriter(stream, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(annotated_rows)
with correctness_tmp.open("w", newline="", encoding="utf-8") as stream:
    writer = csv.DictWriter(stream, fieldnames=correctness_fields)
    writer.writeheader()
    writer.writerows(correctness_rows)
with summary_tmp.open("w", newline="", encoding="utf-8") as stream:
    writer = csv.DictWriter(stream, fieldnames=summary_fields)
    writer.writeheader()
    writer.writerows(summary_rows)

# Publish only after every retained artifact, semantic comparison and summary
# calculation succeeded. A failed validation leaves no apparently final CSV.
combined_tmp.replace(combined_path)
correctness_tmp.replace(correctness_path)
summary_tmp.replace(summary_path)
print(f"combined A/B rows: {len(annotated_rows)} -> {combined_path}")
print(f"A/B summary rows: {len(summary_rows)} -> {summary_path}")
print(f"A/B semantic checks: {len(correctness_rows)} -> {correctness_path}")
PY

CURRENT_ARM='complete'
write_ab_manifest 'COMPLETED'
write_job_status 'RUNNING' 'running'

printf 'final A/B outputs:\n'
find "${AB_OUTPUT_DIR}" -maxdepth 2 -type f -print | sort
cluster_log "controlled backend A/B outputs: ${AB_OUTPUT_DIR}"
