from __future__ import annotations

import numpy as np
import pytest

from _cli import assert_same_partition, binary_available, run_binary


pytestmark = pytest.mark.skipif(not binary_available(), reason="CUDA test binary not built")


def _to_numpy(value):
    cupy = pytest.importorskip("cupy")
    if hasattr(value, "to_cupy"):
        value = value.to_cupy()
    return cupy.asnumpy(cupy.asarray(value))


def _cuml_reference(cuml_cluster, cupy, x_gpu, n_rows, eps, minpts):
    model = cuml_cluster.DBSCAN(
        eps=float(eps), min_samples=int(minpts)
    ).fit(x_gpu)
    labels = _to_numpy(model.labels_).astype(np.int32, copy=False)
    core = np.zeros(n_rows, dtype=np.int32)
    core[
        _to_numpy(model.core_sample_indices_).astype(np.int64, copy=False)
    ] = 1
    return labels, core


def _record_partition_metrics(record_property, prefix, actual, expected):
    ari, ami = assert_same_partition(actual, expected)
    record_property(f"{prefix}_ari", f"{ari:.12g}")
    record_property(f"{prefix}_ami", f"{ami:.12g}")


@pytest.mark.parametrize(
    "mode,eps,minpts",
    [
        ("seq", [0.25], [3]),
        ("multi_eps", [0.15, 0.25, 0.5], [3]),
        ("multi_minpts", [0.25], [1, 3, 5, 8]),
        ("multi_both", [0.15, 0.25, 0.5], [1, 3, 5, 8]),
    ],
)
def test_every_mode_slice_matches_individual_cuml_call(
    tmp_path, record_property, mode, eps, minpts
):
    cupy = pytest.importorskip("cupy")
    cuml_cluster = pytest.importorskip("cuml.cluster")
    rng = np.random.default_rng(7)
    left = rng.normal(loc=(-2.0, 0.0), scale=0.08, size=(20, 2))
    right = rng.normal(loc=(2.0, 0.0), scale=0.08, size=(20, 2))
    x = np.asarray(np.vstack([left, right]), dtype=np.float32)
    actual = run_binary(tmp_path, x, mode, eps, minpts, batch_rows=11)
    x_gpu = cupy.asarray(x)

    for eps_index, eps_value in enumerate(eps):
        for minpts_index, minpts_value in enumerate(minpts):
            expected_labels, expected_core = _cuml_reference(
                cuml_cluster,
                cupy,
                x_gpu,
                len(x),
                eps_value,
                minpts_value,
            )
            group = eps_index * len(minpts) + minpts_index
            assert np.array_equal(actual.core[group], expected_core)
            _record_partition_metrics(
                record_property,
                f"{mode}_eps{eps_index}_minpts{minpts_index}",
                actual.labels[group],
                expected_labels,
            )


@pytest.mark.parametrize(
    "x,eps,minpts",
    [
        (
            np.array([[0.0], [0.0], [0.0], [2.0], [2.0], [2.0]], dtype=np.float32),
            1.0e-7,
            2,
        ),
        (
            np.array([[0.0], [2.0], [4.0], [6.0]], dtype=np.float32),
            0.1,
            2,
        ),
        (
            np.array([[0.0], [2.0], [4.0]], dtype=np.float32),
            1.0e-7,
            1,
        ),
        (
            np.array([[0.0], [10.0], [100.0], [1000.0]], dtype=np.float32),
            1.0e6,
            2,
        ),
    ],
)
def test_single_edge_cases_match_cuml(
    tmp_path, record_property, x, eps, minpts
):
    cupy = pytest.importorskip("cupy")
    cuml_cluster = pytest.importorskip("cuml.cluster")
    actual = run_binary(tmp_path, x, "seq", [eps], [minpts])
    expected_labels, expected_core = _cuml_reference(
        cuml_cluster,
        cupy,
        cupy.asarray(x),
        len(x),
        eps,
        minpts,
    )
    assert np.array_equal(actual.core[0], expected_core)
    _record_partition_metrics(
        record_property,
        f"seq_edge_eps{eps}_minpts{minpts}",
        actual.labels[0],
        expected_labels,
    )


def test_high_dimensional_tiled_grid_matches_cuml(tmp_path, record_property):
    cupy = pytest.importorskip("cupy")
    cuml_cluster = pytest.importorskip("cuml.cluster")
    # Use distances with a wide margin from both epsilon thresholds. This keeps
    # the test sensitive to the D=33 tiled tail without making it dependent on
    # harmless floating-point accumulation-order differences versus cuML.
    left = np.full((32, 33), -1.0, dtype=np.float32)
    right = np.full((32, 33), 1.0, dtype=np.float32)
    for point_index in range(32):
        left[point_index, point_index] += 0.04
        right[point_index, point_index] += 0.04
    x = np.asarray(np.vstack([left, right]), dtype=np.float32)
    eps = [0.02, 0.08]
    minpts = [2, 5]
    actual = run_binary(
        tmp_path,
        x,
        "multi_both",
        eps,
        minpts,
        batch_rows=13,
        distance_backend="tiled",
    )
    assert actual.metadata["distance_backend_resolved"] == "tiled"
    x_gpu = cupy.asarray(x)

    for eps_index, eps_value in enumerate(eps):
        for minpts_index, minpts_value in enumerate(minpts):
            expected_labels, expected_core = _cuml_reference(
                cuml_cluster,
                cupy,
                x_gpu,
                len(x),
                eps_value,
                minpts_value,
            )
            group = eps_index * len(minpts) + minpts_index
            assert np.array_equal(actual.core[group], expected_core)
            _record_partition_metrics(
                record_property,
                f"tiled_d33_eps{eps_index}_minpts{minpts_index}",
                actual.labels[group],
                expected_labels,
            )
