from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest


@dataclass
class BinaryResult:
    labels: np.ndarray
    core: np.ndarray
    counts: np.ndarray
    metadata: dict[str, str]
    stdout: str


def binary_candidate() -> Path:
    override = os.environ.get("DBSCAN_MULTI_BIN")
    if override:
        return Path(override)
    suffix = ".exe" if os.name == "nt" else ""
    return Path(__file__).resolve().parents[1] / "build" / f"cuml_based_dbscan{suffix}"


def binary_available() -> bool:
    return binary_candidate().is_file()


def binary_path() -> Path:
    path = binary_candidate()
    if not path.is_file():
        pytest.skip(f"CUDA test binary not found: {path}")
    return path


def parse_stdout(stdout: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for token in stdout.split():
        if "=" in token:
            key, value = token.split("=", 1)
            parsed[key] = value
    return parsed


def mode_arguments(mode: str, eps: list[float], minpts: list[int]) -> list[str]:
    if mode == "seq":
        assert len(eps) == len(minpts) == 1
        return [str(eps[0]), str(minpts[0])]
    if mode == "multi_eps":
        assert len(minpts) == 1
        return [str(minpts[0]), str(len(eps)), *(str(value) for value in eps)]
    if mode == "multi_minpts":
        assert len(eps) == 1
        return [str(eps[0]), str(len(minpts)), *(str(value) for value in minpts)]
    if mode == "multi_both":
        return [
            str(len(eps)),
            str(len(minpts)),
            *(str(value) for value in eps),
            *(str(value) for value in minpts),
        ]
    raise ValueError(mode)


def run_binary(
    tmp_path: Path,
    x: np.ndarray,
    mode: str,
    eps: list[float],
    minpts: list[int],
    *,
    batch_rows: int | None = None,
    config_batch_size: int | None = None,
    distance_backend: str | None = None,
    graph_backend: str | None = None,
    max_graph_mib: float | None = None,
) -> BinaryResult:
    executable = binary_path()
    x = np.ascontiguousarray(x, dtype=np.float32)
    n, d = x.shape
    input_path = tmp_path / f"{mode}_input.bin"
    labels_path = tmp_path / f"{mode}_labels.bin"
    core_path = tmp_path / f"{mode}_core.bin"
    counts_path = tmp_path / f"{mode}_counts.bin"
    x.tofile(input_path)
    command = [
        str(executable),
        mode,
        str(input_path),
        str(labels_path),
        str(core_path),
        str(n),
        str(d),
        *mode_arguments(mode, eps, minpts),
        "--counts-output",
        str(counts_path),
        "--no-warmup",
    ]
    if batch_rows is not None:
        command += ["--batch-rows", str(batch_rows)]
    if config_batch_size is not None:
        command += ["--config-batch-size", str(config_batch_size)]
    if distance_backend is not None:
        command += ["--distance-backend", distance_backend]
    if graph_backend is not None:
        command += ["--graph-backend", graph_backend]
    if max_graph_mib is not None:
        command += ["--max-graph-mbytes", str(max_graph_mib)]
    completed = subprocess.run(command, text=True, capture_output=True, timeout=120)
    if completed.returncode:
        raise AssertionError(
            f"command failed ({completed.returncode})\nstdout:\n{completed.stdout}\n"
            f"stderr:\n{completed.stderr}"
        )

    groups = len(eps) * len(minpts)
    labels = np.fromfile(labels_path, dtype=np.int32)
    core = np.fromfile(core_path, dtype=np.int32)
    counts = np.fromfile(counts_path, dtype=np.int32)
    assert labels.size == groups * n
    assert core.size == groups * n
    assert counts.size == len(eps) * n
    assert set(np.unique(core)).issubset({0, 1})
    return BinaryResult(
        labels=labels.reshape(groups, n),
        core=core.reshape(groups, n),
        counts=counts.reshape(len(eps), n),
        metadata=parse_stdout(completed.stdout),
        stdout=completed.stdout,
    )


def sklearn_reference(x: np.ndarray, eps: float, minpts: int) -> tuple[np.ndarray, np.ndarray]:
    sklearn_cluster = pytest.importorskip("sklearn.cluster")
    model = sklearn_cluster.DBSCAN(
        eps=float(eps), min_samples=int(minpts), metric="euclidean", algorithm="brute"
    ).fit(np.asarray(x, dtype=np.float32))
    core = np.zeros(len(x), dtype=np.int32)
    core[np.asarray(model.core_sample_indices_, dtype=np.int64)] = 1
    return np.asarray(model.labels_, dtype=np.int32), core


def partition_scores(actual: np.ndarray, expected: np.ndarray) -> tuple[float, float]:
    metrics = pytest.importorskip("sklearn.metrics")
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    return (
        float(metrics.adjusted_rand_score(expected, actual)),
        float(metrics.adjusted_mutual_info_score(expected, actual)),
    )


def assert_same_partition(
    actual: np.ndarray, expected: np.ndarray
) -> tuple[float, float]:
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    assert np.array_equal(actual < 0, expected < 0)
    assert len(set(actual[actual >= 0].tolist())) == len(
        set(expected[expected >= 0].tolist())
    )
    ari, ami = partition_scores(actual, expected)
    assert ari == pytest.approx(1.0)
    assert ami == pytest.approx(1.0)
    return ari, ami
