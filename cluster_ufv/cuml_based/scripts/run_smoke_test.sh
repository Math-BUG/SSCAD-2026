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
cluster_configure_cpu_threads
cluster_require_gpu_job

PYTHON_PATH="$(cluster_python)"
CUDA_ARCH="$(cluster_detect_cuda_arch)"
export CUDA_ARCH

BUILD_DIR="${CUML_BASED_BUILD_DIR:-${CUML_BASED_ROOT}/build}"
BINARY="${CUML_BASED_BINARY:-${BUILD_DIR}/cuml_based_dbscan}"
WORK_DIR="${SMOKE_WORK_DIR:-${CUML_BASED_ROOT}/results/smoke/${SLURM_JOB_ID:-manual}}"
mkdir -p -- "${WORK_DIR}"

if [[ "${SMOKE_SKIP_ENVIRONMENT_REPORT:-0}" != "1" ]]; then
  CHECK_REQUIRE_GPU=1 \
    CHECK_REQUIRE_NVCC=1 \
    CHECK_REQUIRE_PYTHON=1 \
    UFV_PURGE_MODULES=0 \
    bash "${SCRIPT_DIR}/check_cluster_environment.sh" |
    tee "${WORK_DIR}/environment.txt"
fi

if [[ "${SMOKE_SKIP_BUILD:-0}" != "1" ]]; then
  CUML_BASED_BUILD_DIR="${BUILD_DIR}" \
    UFV_PURGE_MODULES=0 \
    bash "${SCRIPT_DIR}/build_cluster_ufv.sh" |
    tee "${WORK_DIR}/build.log"
fi

if [[ ! -x "${BINARY}" && -x "${BUILD_DIR}/${CMAKE_BUILD_TYPE:-Release}/cuml_based_dbscan" ]]; then
  BINARY="${BUILD_DIR}/${CMAKE_BUILD_TYPE:-Release}/cuml_based_dbscan"
fi
[[ -x "${BINARY}" ]] ||
  cluster_die "cuml_based_dbscan is not executable: ${BINARY}"

INPUT_PATH="${WORK_DIR}/points_f32.bin"
"${PYTHON_PATH}" - "${INPUT_PATH}" <<'PY'
from pathlib import Path
import sys

import numpy as np

points = np.asarray(
    [
        [0.0, 0.0],
        [0.1, 0.0],
        [0.0, 0.1],
        [10.0, 10.0],
        [10.1, 10.0],
        [10.0, 10.1],
        [30.0, 30.0],
        [40.0, 40.0],
    ],
    dtype=np.float32,
)
path = Path(sys.argv[1])
path.parent.mkdir(parents=True, exist_ok=True)
points.tofile(path)
print(f"wrote {points.shape[0]}x{points.shape[1]} float32 points to {path}")
PY

EXECUTION_LOG="${WORK_DIR}/execution.log"
: >"${EXECUTION_LOG}"

run_mode() {
  printf 'command:' | tee -a "${EXECUTION_LOG}"
  printf ' %q' "$@" | tee -a "${EXECUTION_LOG}"
  printf '\n' | tee -a "${EXECUTION_LOG}"
  "$@" 2>&1 | tee -a "${EXECUTION_LOG}"
}

# CLI: mode input labels core n d <mode-specific runtime parameter vectors>.
run_mode \
  "${BINARY}" seq \
  "${INPUT_PATH}" "${WORK_DIR}/seq_labels.bin" "${WORK_DIR}/seq_core.bin" \
  8 2 0.25 3
run_mode \
  "${BINARY}" multi_eps \
  "${INPUT_PATH}" "${WORK_DIR}/multi_eps_labels.bin" "${WORK_DIR}/multi_eps_core.bin" \
  8 2 3 2 0.05 0.25
run_mode \
  "${BINARY}" multi_minpts \
  "${INPUT_PATH}" "${WORK_DIR}/multi_minpts_labels.bin" "${WORK_DIR}/multi_minpts_core.bin" \
  8 2 0.25 2 1 3
run_mode \
  "${BINARY}" multi_both \
  "${INPUT_PATH}" "${WORK_DIR}/multi_both_labels.bin" "${WORK_DIR}/multi_both_core.bin" \
  8 2 2 2 0.05 0.25 1 3

export SMOKE_REQUIRE_CUML="${SMOKE_REQUIRE_CUML:-0}"
"${PYTHON_PATH}" - "${WORK_DIR}" <<'PY'
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import numpy as np


work_dir = Path(sys.argv[1])
points = np.fromfile(work_dir / "points_f32.bin", dtype=np.float32).reshape(8, 2)

noise = np.full(8, -1, dtype=np.int32)
two_clusters = np.asarray([0, 0, 0, 1, 1, 1, -1, -1], dtype=np.int32)
four_clusters = np.asarray([0, 0, 0, 1, 1, 1, 2, 3], dtype=np.int32)
singletons = np.arange(8, dtype=np.int32)

expected_labels = {
    "seq": [two_clusters],
    "multi_eps": [noise, two_clusters],
    "multi_minpts": [four_clusters, two_clusters],
    # combo = eps_index * n_minpts + minpts_index
    "multi_both": [singletons, noise, four_clusters, two_clusters],
}
expected_core = {
    "seq": [np.asarray([1, 1, 1, 1, 1, 1, 0, 0], dtype=np.int32)],
    "multi_eps": [
        np.zeros(8, dtype=np.int32),
        np.asarray([1, 1, 1, 1, 1, 1, 0, 0], dtype=np.int32),
    ],
    "multi_minpts": [
        np.ones(8, dtype=np.int32),
        np.asarray([1, 1, 1, 1, 1, 1, 0, 0], dtype=np.int32),
    ],
    "multi_both": [
        np.ones(8, dtype=np.int32),
        np.zeros(8, dtype=np.int32),
        np.ones(8, dtype=np.int32),
        np.asarray([1, 1, 1, 1, 1, 1, 0, 0], dtype=np.int32),
    ],
}


def assert_equivalent_partition(actual: np.ndarray, expected: np.ndarray, name: str) -> None:
    actual = np.asarray(actual, dtype=np.int32)
    expected = np.asarray(expected, dtype=np.int32)
    if not np.array_equal(actual == -1, expected == -1):
        raise AssertionError(
            f"{name}: noise mask mismatch; actual={actual.tolist()} expected={expected.tolist()}"
        )
    non_noise = np.flatnonzero(expected != -1)
    for offset, left in enumerate(non_noise):
        for right in non_noise[offset:]:
            actual_same = bool(actual[left] == actual[right])
            expected_same = bool(expected[left] == expected[right])
            if actual_same != expected_same:
                raise AssertionError(
                    f"{name}: partition mismatch for points {left},{right}; "
                    f"actual={actual.tolist()} expected={expected.tolist()}"
                )


summary: dict[str, object] = {"modes": {}, "cuml_comparison": "not attempted"}
for mode, label_groups in expected_labels.items():
    labels = np.fromfile(work_dir / f"{mode}_labels.bin", dtype=np.int32)
    core = np.fromfile(work_dir / f"{mode}_core.bin", dtype=np.int32)
    expected_count = len(label_groups) * 8
    if labels.size != expected_count:
        raise AssertionError(f"{mode}: expected {expected_count} labels, got {labels.size}")
    if core.size != expected_count:
        raise AssertionError(f"{mode}: expected {expected_count} core flags, got {core.size}")

    labels = labels.reshape(len(label_groups), 8)
    core = core.reshape(len(label_groups), 8)
    for group_index, expected in enumerate(label_groups):
        assert_equivalent_partition(
            labels[group_index], expected, f"{mode}[{group_index}]"
        )
        if not np.array_equal(core[group_index], expected_core[mode][group_index]):
            raise AssertionError(
                f"{mode}[{group_index}]: core mask mismatch; "
                f"actual={core[group_index].tolist()} "
                f"expected={expected_core[mode][group_index].tolist()}"
            )
    summary["modes"][mode] = {
        "groups": len(label_groups),
        "labels": int(labels.size),
        "core_flags": int(core.size),
    }

require_cuml = os.environ.get("SMOKE_REQUIRE_CUML", "0") == "1"
try:
    import cupy as cp
    from cuml.cluster import DBSCAN
except Exception as exc:
    summary["cuml_comparison"] = f"skipped: {type(exc).__name__}: {exc}"
    if require_cuml:
        raise RuntimeError(
            "SMOKE_REQUIRE_CUML=1, but CuPy/cuML could not be imported"
        ) from exc
else:
    model = DBSCAN(eps=0.25, min_samples=3)
    model.fit(cp.asarray(points))
    cuml_labels = cp.asnumpy(cp.asarray(model.labels_)).astype(np.int32, copy=False)
    own_labels = np.fromfile(work_dir / "seq_labels.bin", dtype=np.int32)
    assert_equivalent_partition(own_labels, cuml_labels, "seq versus cuML")
    summary["cuml_comparison"] = "partition match"

report_path = work_dir / "smoke_report.json"
report_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(json.dumps(summary, indent=2, sort_keys=True))
print(f"smoke test passed; report: {report_path}")
PY

cluster_log "smoke outputs: ${WORK_DIR}"
