from __future__ import annotations

import numpy as np
import pytest

from _cli import (
    assert_same_partition,
    binary_available,
    run_binary,
    sklearn_reference,
)


pytestmark = pytest.mark.skipif(
    not binary_available(), reason="CUDA test binary not built"
)


def assert_backend_results_match(direct, tiled) -> None:
    assert np.array_equal(tiled.counts, direct.counts)
    assert np.array_equal(tiled.core, direct.core)
    assert tiled.labels.shape == direct.labels.shape
    for group in range(direct.labels.shape[0]):
        assert_same_partition(tiled.labels[group], direct.labels[group])


@pytest.mark.parametrize(
    ("mode", "eps", "minpts"),
    [
        ("seq", [0.8], [3]),
        ("multi_eps", [1.0, 0.25, 1.0], [3]),
        ("multi_minpts", [0.8], [5, 1, 3]),
        ("multi_both", [1.0, 0.25, 1.0], [5, 1, 3]),
    ],
)
def test_direct_and_tiled_match_in_every_mode(
    tmp_path, mode, eps, minpts
):
    rng = np.random.default_rng(20260730)
    centers = np.asarray([-1.0, 0.0, 1.0], dtype=np.float32)
    x = np.vstack(
        [
            rng.normal(center, 0.04, size=(11, 33))
            for center in centers
        ]
    ).astype(np.float32)
    x = np.vstack([x, x[0], x[12]])

    direct = run_binary(
        tmp_path,
        x,
        mode,
        eps,
        minpts,
        batch_rows=5,
        config_batch_size=2,
        distance_backend="direct",
        graph_backend="csr",
    )
    tiled = run_binary(
        tmp_path,
        x,
        mode,
        eps,
        minpts,
        batch_rows=5,
        config_batch_size=2,
        distance_backend="tiled",
        graph_backend="csr",
    )

    assert_backend_results_match(direct, tiled)
    assert direct.metadata["distance_backend_requested"] == "direct"
    assert direct.metadata["distance_backend_resolved"] == "direct"
    assert tiled.metadata["distance_backend_requested"] == "tiled"
    assert tiled.metadata["distance_backend_resolved"] == "tiled"
    assert tiled.metadata["distance_tile_rows"] == "8"
    assert tiled.metadata["distance_tile_columns"] == "32"
    assert tiled.metadata["distance_feature_tile"] == "32"


@pytest.mark.parametrize(
    ("mode", "eps", "minpts"),
    [
        ("seq", [0.8], [3]),
        ("multi_eps", [1.0, 0.25, 1.0], [3]),
        ("multi_minpts", [0.8], [5, 1, 3]),
        ("multi_both", [1.0, 0.25, 1.0], [5, 1, 3]),
    ],
)
def test_direct_and_cublas_match_in_every_mode(
    tmp_path, mode, eps, minpts
):
    rng = np.random.default_rng(20260731)
    centers = np.asarray([-1.0, 0.0, 1.0], dtype=np.float32)
    x = np.vstack(
        [
            rng.normal(center, 0.04, size=(11, 129))
            for center in centers
        ]
    ).astype(np.float32)
    x = np.vstack([x, x[0], x[12]])

    direct = run_binary(
        tmp_path,
        x,
        mode,
        eps,
        minpts,
        batch_rows=5,
        config_batch_size=2,
        distance_backend="direct",
        graph_backend="csr",
    )
    cublas = run_binary(
        tmp_path,
        x,
        mode,
        eps,
        minpts,
        batch_rows=5,
        config_batch_size=2,
        distance_backend="cublas",
        graph_backend="csr",
    )

    assert_backend_results_match(direct, cublas)
    assert cublas.metadata["distance_backend_requested"] == "cublas"
    assert cublas.metadata["distance_backend_resolved"] == "cublas"
    assert cublas.metadata["distance_tile_rows"] == "5"
    assert cublas.metadata["distance_tile_columns"] == str(x.shape[0])
    assert cublas.metadata["distance_feature_tile"] == str(x.shape[1])
    assert int(cublas.metadata["distance_workspace_bytes"]) > 0


@pytest.mark.parametrize("dimensions", [1, 3, 17, 33, 257])
def test_tiled_dimension_tails_match_direct(tmp_path, dimensions):
    rng = np.random.default_rng(1000 + dimensions)
    x = rng.normal(0.0, 0.1, size=(17, dimensions)).astype(np.float32)
    direct = run_binary(
        tmp_path,
        x,
        "multi_both",
        [0.0, 0.5],
        [1, 4],
        batch_rows=3,
        distance_backend="direct",
    )
    tiled = run_binary(
        tmp_path,
        x,
        "multi_both",
        [0.0, 0.5],
        [1, 4],
        batch_rows=3,
        distance_backend="tiled",
    )
    assert_backend_results_match(direct, tiled)


@pytest.mark.parametrize("dimensions", [1, 17, 33, 257])
def test_cublas_dimension_tails_match_direct(tmp_path, dimensions):
    rng = np.random.default_rng(3000 + dimensions)
    x = rng.normal(0.0, 0.1, size=(17, dimensions)).astype(np.float32)
    direct = run_binary(
        tmp_path,
        x,
        "multi_both",
        [0.0, 0.5],
        [1, 4],
        batch_rows=3,
        distance_backend="direct",
    )
    cublas = run_binary(
        tmp_path,
        x,
        "multi_both",
        [0.0, 0.5],
        [1, 4],
        batch_rows=3,
        distance_backend="cublas",
    )
    assert_backend_results_match(direct, cublas)


@pytest.mark.parametrize("distance_backend", ["direct", "tiled", "cublas"])
def test_empty_multi_eps_csr_accepts_omitted_edge_levels(
    tmp_path, distance_backend
):
    # Every off-diagonal distance is greater than max(eps), so the valid CSR
    # representation has nnz=0 and therefore null column/edge-level buffers.
    x = (np.arange(7, dtype=np.float32) * np.float32(10.0)).reshape(-1, 1)
    result = run_binary(
        tmp_path,
        x,
        "multi_both",
        [0.0, 0.5],
        [1, 2],
        batch_rows=2,
        config_batch_size=3,
        distance_backend=distance_backend,
        graph_backend="csr",
    )

    assert result.metadata["graph_backend_resolved"] == "csr"
    assert result.metadata["distance_backend_resolved"] == distance_backend
    assert int(result.metadata["nnz"]) == 0
    assert int(result.metadata["edge_levels_materialized"]) == 1
    assert np.array_equal(result.counts, np.ones_like(result.counts))

    minpts_one_groups = result.core[[0, 2]]
    minpts_two_groups = result.core[[1, 3]]
    assert np.array_equal(minpts_one_groups, np.ones_like(minpts_one_groups))
    assert np.array_equal(minpts_two_groups, np.zeros_like(minpts_two_groups))

    for labels in result.labels[[0, 2]]:
        assert np.all(labels >= 0)
        assert len(np.unique(labels)) == len(x)
    assert np.all(result.labels[[1, 3]] == -1)


@pytest.mark.parametrize(
    ("n_rows", "batch_rows"), [(31, 8), (32, 9), (33, 8)]
)
def test_tiled_dense_graph_matches_direct_at_tile_boundaries(
    tmp_path, n_rows, batch_rows
):
    rng = np.random.default_rng(n_rows)
    x = rng.normal(size=(n_rows, 33)).astype(np.float32)
    direct = run_binary(
        tmp_path,
        x,
        "seq",
        [1.0e6],
        [1],
        batch_rows=batch_rows,
        distance_backend="direct",
    )
    tiled = run_binary(
        tmp_path,
        x,
        "seq",
        [1.0e6],
        [1],
        batch_rows=batch_rows,
        distance_backend="tiled",
    )
    assert_backend_results_match(direct, tiled)
    assert np.array_equal(tiled.labels, direct.labels)
    assert np.all(tiled.counts == n_rows)


def test_tiled_includes_distance_equal_to_eps(tmp_path):
    x = np.asarray([[0.0, 0.0], [3.0, 4.0], [20.0, 20.0]], dtype=np.float32)
    result = run_binary(
        tmp_path,
        x,
        "seq",
        [5.0],
        [2],
        batch_rows=1,
        distance_backend="tiled",
    )
    assert np.array_equal(result.counts[0], np.asarray([2, 2, 1]))
    assert np.array_equal(result.core[0], np.asarray([1, 1, 0]))


def test_cublas_includes_distance_equal_to_eps(tmp_path):
    x = np.asarray([[0.0, 0.0], [3.0, 4.0], [20.0, 20.0]], dtype=np.float32)
    result = run_binary(
        tmp_path,
        x,
        "seq",
        [5.0],
        [2],
        batch_rows=1,
        distance_backend="cublas",
    )
    assert np.array_equal(result.counts[0], np.asarray([2, 2, 1]))
    assert np.array_equal(result.core[0], np.asarray([1, 1, 0]))


def test_cublas_refines_cancellation_near_eps_boundaries(tmp_path):
    x = np.full((4, 33), 10_000.0, dtype=np.float32)
    x[1, 0] += np.float32(0.25)
    x[2, 1] += np.float32(1.0)
    x[3] = x[0]

    direct = run_binary(
        tmp_path,
        x,
        "multi_eps",
        [0.0, 0.125, 0.25],
        [2],
        batch_rows=2,
        distance_backend="direct",
    )
    cublas = run_binary(
        tmp_path,
        x,
        "multi_eps",
        [0.0, 0.125, 0.25],
        [2],
        batch_rows=2,
        distance_backend="cublas",
    )
    assert_backend_results_match(direct, cublas)


def test_tiled_uint16_edge_levels_match_direct(tmp_path):
    x = np.asarray([[0.0], [0.5], [1.0], [3.0]], dtype=np.float32)
    eps = np.linspace(0.0, 4.0, 257, dtype=np.float32).tolist()[::-1]
    direct = run_binary(
        tmp_path,
        x,
        "multi_eps",
        eps,
        [2],
        distance_backend="direct",
        graph_backend="csr",
    )
    tiled = run_binary(
        tmp_path,
        x,
        "multi_eps",
        eps,
        [2],
        distance_backend="tiled",
        graph_backend="csr",
    )
    assert_backend_results_match(direct, tiled)
    assert tiled.metadata["edge_level_type"] == "uint16"


def test_auto_selects_direct_for_small_work_and_tiled_for_high_dimension(
    tmp_path,
):
    rng = np.random.default_rng(77)
    small = rng.normal(size=(63, 64)).astype(np.float32)
    small_auto = run_binary(
        tmp_path,
        small,
        "seq",
        [0.0],
        [1],
        distance_backend="auto",
        graph_backend="csr",
    )
    assert small_auto.metadata["distance_backend_requested"] == "auto"
    assert small_auto.metadata["distance_backend_resolved"] == "direct"

    high_dimensional = rng.normal(size=(64, 32)).astype(np.float32)
    auto = run_binary(
        tmp_path,
        high_dimensional,
        "seq",
        [0.0],
        [1],
        distance_backend="auto",
        graph_backend="csr",
    )
    explicit = run_binary(
        tmp_path,
        high_dimensional,
        "seq",
        [0.0],
        [1],
        distance_backend="tiled",
        graph_backend="csr",
    )
    assert auto.metadata["distance_backend_requested"] == "auto"
    assert auto.metadata["distance_backend_resolved"] == "tiled"
    assert_backend_results_match(explicit, auto)

    small_batch = run_binary(
        tmp_path,
        high_dimensional,
        "seq",
        [0.0],
        [1],
        batch_rows=3,
        distance_backend="auto",
        graph_backend="csr",
    )
    assert small_batch.metadata["distance_backend_resolved"] == "direct"


def test_auto_selects_cublas_for_large_high_dimensional_work(tmp_path):
    rng = np.random.default_rng(8080)
    x = rng.normal(size=(128, 128)).astype(np.float32)
    direct = run_binary(
        tmp_path,
        x,
        "seq",
        [15.0],
        [3],
        batch_rows=31,
        distance_backend="direct",
        graph_backend="csr",
    )
    auto = run_binary(
        tmp_path,
        x,
        "seq",
        [15.0],
        [3],
        batch_rows=31,
        distance_backend="auto",
        graph_backend="csr",
    )
    assert auto.metadata["distance_backend_requested"] == "auto"
    assert auto.metadata["distance_backend_resolved"] == "cublas"
    assert_backend_results_match(direct, auto)


def test_tiled_high_dimensional_result_matches_sklearn(tmp_path):
    rng = np.random.default_rng(42)
    centers = np.asarray([-2.0, 0.0, 2.0], dtype=np.float32)
    x = np.vstack(
        [
            rng.normal(center, 0.025, size=(24, 257))
            for center in centers
        ]
    ).astype(np.float32)
    x = np.vstack([x, np.full((2, 257), 20.0, dtype=np.float32)])

    result = run_binary(
        tmp_path,
        x,
        "seq",
        [1.0],
        [5],
        distance_backend="tiled",
    )
    expected_labels, expected_core = sklearn_reference(x, 1.0, 5)
    assert_same_partition(result.labels[0], expected_labels)
    assert np.array_equal(result.core[0], expected_core)
