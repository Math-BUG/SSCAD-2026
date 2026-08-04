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
DISTANCE_BACKEND="${DBSCAN_DISTANCE_BACKEND:-auto}"
case "${DISTANCE_BACKEND}" in
  auto|direct|tiled|cublas) ;;
  *) cluster_die 'DBSCAN_DISTANCE_BACKEND must be auto, direct, tiled, or cublas' ;;
esac
GRAPH_BACKEND="${DBSCAN_GRAPH_BACKEND:-auto}"
case "${GRAPH_BACKEND}" in
  auto|csr|packed|streaming) ;;
  *) cluster_die 'DBSCAN_GRAPH_BACKEND must be auto, csr, packed, or streaming' ;;
esac
mkdir -p -- "${WORK_DIR}"

if [[ "${SMOKE_SKIP_SOURCE_MANIFEST:-0}" != "1" ]]; then
  SOURCE_TREE_SHA256="$(
    "${PYTHON_PATH}" "${SCRIPT_DIR}/write_source_manifest.py" \
      --project-dir "${CUML_BASED_ROOT}" \
      --output "${WORK_DIR}/source_manifest.json"
  )"
  [[ "${SOURCE_TREE_SHA256}" =~ ^[0-9a-f]{64}$ ]] ||
    cluster_die "invalid source tree digest: ${SOURCE_TREE_SHA256}"
  printf 'source_tree_sha256=%s\n' "${SOURCE_TREE_SHA256}"
fi

if [[ "${SMOKE_SKIP_ENVIRONMENT_REPORT:-0}" != "1" ]]; then
  CHECK_REQUIRE_GPU=1 \
    CHECK_REQUIRE_NVCC=1 \
    CHECK_REQUIRE_PYTHON=1 \
    UFV_PURGE_MODULES=0 \
    bash "${SCRIPT_DIR}/check_cluster_environment.sh" |
    tee "${WORK_DIR}/environment.txt"
fi

command -v flock >/dev/null 2>&1 ||
  cluster_die 'flock is required to snapshot the shared build safely'
mkdir -p -- "${BUILD_DIR}"
exec 7>"${BUILD_DIR}/.cluster_build.lock"
flock 7

if [[ "${SMOKE_SKIP_BUILD:-0}" != "1" ]]; then
  CUML_BASED_BUILD_DIR="${BUILD_DIR}" \
    CUML_BASED_BUILD_LOCK_HELD=1 \
    CUML_BASED_BUILD_TARGET=cuml_based_dbscan \
    UFV_PURGE_MODULES=0 \
    bash "${SCRIPT_DIR}/build_cluster_ufv.sh" |
    tee "${WORK_DIR}/build.log"
fi

if [[ ! -x "${BINARY}" && -x "${BUILD_DIR}/${CMAKE_BUILD_TYPE:-Release}/cuml_based_dbscan" ]]; then
  BINARY="${BUILD_DIR}/${CMAKE_BUILD_TYPE:-Release}/cuml_based_dbscan"
fi
[[ -x "${BINARY}" ]] ||
  cluster_die "cuml_based_dbscan is not executable: ${BINARY}"

SMOKE_BINARY_DIR="${WORK_DIR}/bin"
SMOKE_BINARY="${SMOKE_BINARY_DIR}/cuml_based_dbscan"
SMOKE_BINARY_TEMP="${SMOKE_BINARY}.tmp.$$"
mkdir -p -- "${SMOKE_BINARY_DIR}"
cp -- "${BINARY}" "${SMOKE_BINARY_TEMP}"
chmod 0755 "${SMOKE_BINARY_TEMP}"
mv -f -- "${SMOKE_BINARY_TEMP}" "${SMOKE_BINARY}"
BINARY="${SMOKE_BINARY}"
flock -u 7
exec 7>&-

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

run_mode_capture() {
  local capture_path="$1"
  shift

  : >"${capture_path}"
  printf 'command:' | tee -a "${EXECUTION_LOG}"
  printf ' %q' "$@" | tee -a "${EXECUTION_LOG}"
  printf '\n' | tee -a "${EXECUTION_LOG}"
  "$@" 2>&1 | tee -a "${EXECUTION_LOG}" "${capture_path}"
}

# CLI: mode input labels core n d <mode-specific runtime parameter vectors>.
run_mode \
  "${BINARY}" seq \
  "${INPUT_PATH}" "${WORK_DIR}/seq_labels.bin" "${WORK_DIR}/seq_core.bin" \
  8 2 0.25 3 \
  --distance-backend "${DISTANCE_BACKEND}" \
  --graph-backend "${GRAPH_BACKEND}"
# Exercise the two compact graph paths explicitly, even though the tiny
# default smoke shape is not a performance benchmark.
run_mode \
  "${BINARY}" seq \
  "${INPUT_PATH}" "${WORK_DIR}/seq_tiled_labels.bin" "${WORK_DIR}/seq_tiled_core.bin" \
  8 2 0.25 3 --distance-backend tiled --graph-backend streaming
run_mode \
  "${BINARY}" seq \
  "${INPUT_PATH}" "${WORK_DIR}/seq_packed_labels.bin" "${WORK_DIR}/seq_packed_core.bin" \
  8 2 0.25 3 --distance-backend direct --graph-backend packed
run_mode \
  "${BINARY}" multi_eps \
  "${INPUT_PATH}" "${WORK_DIR}/multi_eps_labels.bin" "${WORK_DIR}/multi_eps_core.bin" \
  8 2 3 2 0.05 0.25 \
  --distance-backend "${DISTANCE_BACKEND}" \
  --graph-backend "${GRAPH_BACKEND}"
run_mode \
  "${BINARY}" multi_minpts \
  "${INPUT_PATH}" "${WORK_DIR}/multi_minpts_labels.bin" "${WORK_DIR}/multi_minpts_core.bin" \
  8 2 0.25 2 1 3 \
  --distance-backend "${DISTANCE_BACKEND}" \
  --graph-backend "${GRAPH_BACKEND}"
run_mode \
  "${BINARY}" multi_both \
  "${INPUT_PATH}" "${WORK_DIR}/multi_both_labels.bin" "${WORK_DIR}/multi_both_core.bin" \
  8 2 2 2 0.05 0.25 1 3 \
  --distance-backend "${DISTANCE_BACKEND}" \
  --graph-backend "${GRAPH_BACKEND}"

# Regression guard for an empty multi-eps CSR. Each point counts itself, but
# eps < the smallest non-self distance, so nnz must remain zero. This is the
# exact shape that used to confuse an empty edge-level array with an omitted
# edge-level array during multi-eps connectivity.
run_mode_capture "${WORK_DIR}/multi_both_csr_empty_stdout.log" \
  "${BINARY}" multi_both \
  "${INPUT_PATH}" \
  "${WORK_DIR}/multi_both_csr_empty_labels.bin" \
  "${WORK_DIR}/multi_both_csr_empty_core.bin" \
  8 2 2 2 0.0 0.05 1 2 \
  --counts-output "${WORK_DIR}/multi_both_csr_empty_counts.bin" \
  --distance-backend direct \
  --graph-backend csr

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
    "seq_tiled": [two_clusters],
    "seq_packed": [two_clusters],
    "multi_eps": [noise, two_clusters],
    "multi_minpts": [four_clusters, two_clusters],
    # combo = eps_index * n_minpts + minpts_index
    "multi_both": [singletons, noise, four_clusters, two_clusters],
    "multi_both_csr_empty": [singletons, noise, singletons, noise],
}
expected_core = {
    "seq": [np.asarray([1, 1, 1, 1, 1, 1, 0, 0], dtype=np.int32)],
    "seq_tiled": [np.asarray([1, 1, 1, 1, 1, 1, 0, 0], dtype=np.int32)],
    "seq_packed": [np.asarray([1, 1, 1, 1, 1, 1, 0, 0], dtype=np.int32)],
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
    "multi_both_csr_empty": [
        np.ones(8, dtype=np.int32),
        np.zeros(8, dtype=np.int32),
        np.ones(8, dtype=np.int32),
        np.zeros(8, dtype=np.int32),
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

empty_csr_counts = np.fromfile(
    work_dir / "multi_both_csr_empty_counts.bin", dtype=np.int32
)
expected_empty_csr_counts = np.ones((2, 8), dtype=np.int32)
if empty_csr_counts.size != expected_empty_csr_counts.size:
    raise AssertionError(
        "multi_both_csr_empty: expected "
        f"{expected_empty_csr_counts.size} counts, got {empty_csr_counts.size}"
    )
empty_csr_counts = empty_csr_counts.reshape(2, 8)
if not np.array_equal(empty_csr_counts, expected_empty_csr_counts):
    raise AssertionError(
        "multi_both_csr_empty: counts must include only each point itself; "
        f"actual={empty_csr_counts.tolist()}"
    )


def parse_metadata(path: Path) -> dict[str, str]:
    metadata: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("implementation="):
            continue
        for token in line.split():
            if "=" in token:
                key, value = token.split("=", 1)
                metadata[key] = value
    if not metadata:
        raise AssertionError(f"no key=value metadata found in {path}")
    return metadata


empty_csr_metadata = parse_metadata(
    work_dir / "multi_both_csr_empty_stdout.log"
)
expected_empty_csr_metadata = {
    "implementation": "cuml_based",
    "mode": "multi_both",
    "groups": "4",
    "n_eps": "2",
    "n_minpts": "2",
    "graph_backend_requested": "csr",
    "graph_backend_resolved": "csr",
    "distance_backend_requested": "direct",
    "distance_backend_resolved": "direct",
    "nnz": "0",
    "edge_levels_materialized": "1",
}
for key, expected in expected_empty_csr_metadata.items():
    actual = empty_csr_metadata.get(key)
    if actual != expected:
        raise AssertionError(
            f"multi_both_csr_empty: metadata {key}={actual!r}, "
            f"expected {expected!r}"
        )

summary["modes"]["multi_both_csr_empty"].update(
    {
        "counts": int(empty_csr_counts.size),
        "neighbor_counts": empty_csr_counts.tolist(),
        "nnz": int(empty_csr_metadata["nnz"]),
        "edge_levels_materialized": int(
            empty_csr_metadata["edge_levels_materialized"]
        ),
        "graph_backend": empty_csr_metadata["graph_backend_resolved"],
        "distance_backend": empty_csr_metadata["distance_backend_resolved"],
    }
)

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
    from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

    model = DBSCAN(eps=0.25, min_samples=3)
    model.fit(cp.asarray(points))
    cuml_labels = cp.asnumpy(cp.asarray(model.labels_)).astype(np.int32, copy=False)
    cuml_core = np.zeros(len(points), dtype=np.int32)
    cuml_core[
        cp.asnumpy(cp.asarray(model.core_sample_indices_)).astype(
            np.int64, copy=False
        )
    ] = 1
    own_labels = np.fromfile(work_dir / "seq_labels.bin", dtype=np.int32)
    own_core = np.fromfile(work_dir / "seq_core.bin", dtype=np.int32)
    assert_equivalent_partition(own_labels, cuml_labels, "seq versus cuML")
    if not np.array_equal(own_core, cuml_core):
        raise AssertionError(
            "seq versus cuML: core mask mismatch; "
            f"actual={own_core.tolist()} expected={cuml_core.tolist()}"
        )
    ari = float(adjusted_rand_score(cuml_labels, own_labels))
    ami = float(adjusted_mutual_info_score(cuml_labels, own_labels))
    if not np.isclose(ari, 1.0) or not np.isclose(ami, 1.0):
        raise AssertionError(f"seq versus cuML: ARI={ari} AMI={ami}")
    summary["cuml_comparison"] = {
        "status": "partition and core match",
        "ari": ari,
        "ami": ami,
        "core_points": int(own_core.sum()),
        "clusters": int(len(set(own_labels[own_labels >= 0].tolist()))),
        "noise_points": int(np.count_nonzero(own_labels < 0)),
    }

report_path = work_dir / "smoke_report.json"
report_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(json.dumps(summary, indent=2, sort_keys=True))
print(f"smoke test passed; report: {report_path}")
PY

cluster_log "smoke outputs: ${WORK_DIR}"
