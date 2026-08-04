from __future__ import annotations

import numpy as np
import pytest

from _cli import (
    assert_same_partition,
    binary_available,
    run_binary,
)


pytestmark = pytest.mark.skipif(
    not binary_available(), reason="CUDA test binary not built"
)


@pytest.mark.parametrize(
    ("mode", "eps", "minpts"),
    [
        ("seq", [0.7], [3]),
        ("multi_eps", [0.35, 0.7, 1.2], [3]),
        ("multi_minpts", [0.7], [1, 3, 6]),
        ("multi_both", [0.35, 0.7, 1.2], [1, 3, 6]),
    ],
)
@pytest.mark.parametrize("distance_backend", ["direct", "tiled", "cublas"])
@pytest.mark.parametrize("graph_backend", ["packed", "streaming"])
def test_compact_graph_backends_match_csr_for_every_runtime_mode(
    tmp_path, mode, eps, minpts, distance_backend, graph_backend
):
    rng = np.random.default_rng(2026)
    x = np.vstack(
        [
            rng.normal(-1.5, 0.15, size=(11, 33)),
            rng.normal(1.5, 0.15, size=(10, 33)),
            rng.normal(7.0, 0.01, size=(2, 33)),
        ]
    ).astype(np.float32)

    csr = run_binary(
        tmp_path,
        x,
        mode,
        eps,
        minpts,
        batch_rows=7,
        config_batch_size=2,
        distance_backend=distance_backend,
        graph_backend="csr",
    )
    actual = run_binary(
        tmp_path,
        x,
        mode,
        eps,
        minpts,
        batch_rows=7,
        config_batch_size=2,
        distance_backend=distance_backend,
        graph_backend=graph_backend,
    )

    assert csr.metadata["graph_backend_requested"] == "csr"
    assert csr.metadata["graph_backend_resolved"] == "csr"
    assert actual.metadata["graph_backend_requested"] == graph_backend
    assert actual.metadata["graph_backend_resolved"] == graph_backend
    assert int(actual.metadata["nnz"]) == int(csr.metadata["nnz"])
    assert np.array_equal(actual.counts, csr.counts)
    assert np.array_equal(actual.core, csr.core)
    for actual_labels, expected_labels in zip(actual.labels, csr.labels):
        assert_same_partition(actual_labels, expected_labels)


def test_graph_auto_resolves_small_sparse_input_to_csr(tmp_path):
    x = np.asarray([[0.0], [0.1], [10.0]], dtype=np.float32)
    result = run_binary(
        tmp_path,
        x,
        "seq",
        [0.2],
        [2],
        distance_backend="direct",
        graph_backend="auto",
    )
    assert result.metadata["graph_backend_requested"] == "auto"
    assert result.metadata["graph_backend_resolved"] == "csr"
    assert result.metadata["graph_selection_reason"] == "auto_tiny_csr"
    assert float(result.metadata["estimated_graph_density"]) >= 0.0
    assert int(result.metadata["estimated_nnz"]) >= 0
    assert int(result.metadata["graph_density_sampled_pairs"]) == 3
    assert int(result.metadata["graph_density_sampled_edges"]) == 1


def test_graph_auto_prioritizes_sparse_csr_for_large_multi_minpts(tmp_path):
    # About 100 neighbors per row puts this case above the ultra-sparse guard
    # while retaining the calibrated sparse-CSR density for large
    # multi-minPts inputs with D <= 64.
    n = 8192
    x = (np.arange(n, dtype=np.float32) * np.float32(0.001)).reshape(-1, 1)
    result = run_binary(
        tmp_path,
        x,
        "multi_minpts",
        [0.05],
        [3, 5, 10, 20],
        batch_rows=512,
        distance_backend="direct",
        graph_backend="auto",
    )
    assert result.metadata["graph_backend_resolved"] == "csr"
    assert result.metadata["graph_selection_reason"] == "auto_sparse_csr"
    assert int(result.metadata["estimated_packed_fits"]) == 1
    assert int(result.metadata["estimated_csr_fits"]) == 1
    density = float(result.metadata["estimated_graph_density"])
    assert 0.001 < density <= 0.02
    assert (
        int(result.metadata["estimated_packed_distance_evaluations"])
        == int(result.metadata["estimated_csr_distance_evaluations"])
    )
    assert int(result.metadata["estimated_packed_peak_bytes"]) > 0


def test_graph_auto_keeps_packed_for_dense_large_multi_minpts(tmp_path):
    # A fully connected input stays outside the calibrated sparse-CSR regime,
    # so the large multi-minPts packed path remains available.
    n = 8192
    x = np.zeros((n, 1), dtype=np.float32)
    result = run_binary(
        tmp_path,
        x,
        "multi_minpts",
        [0.05],
        [3, 5, 10, 20],
        batch_rows=512,
        distance_backend="direct",
        graph_backend="auto",
    )
    assert result.metadata["graph_backend_resolved"] == "packed"
    assert result.metadata["graph_selection_reason"] == "auto_multi_minpts_packed"
    assert float(result.metadata["estimated_graph_density"]) > 0.02
    assert int(result.metadata["estimated_packed_fits"]) == 1
    assert int(result.metadata["estimated_csr_fits"]) == 1
    assert (
        int(result.metadata["estimated_packed_distance_evaluations"])
        <= int(result.metadata["estimated_csr_distance_evaluations"])
    )


def test_fixed_eps_csr_bitset_and_triangular_fallback_match(tmp_path):
    # With no off-diagonal neighbors, row_offsets are about 1 KiB while the
    # N=257 triangular bitset is about 4 KiB. A 0.002 MiB graph cap therefore
    # keeps the CSR viable but forces the no-bitset triangular build.
    x = (np.arange(257, dtype=np.float32) * np.float32(10.0)).reshape(-1, 1)
    common = dict(
        mode="multi_minpts",
        eps=[0.01],
        minpts=[1, 2],
        batch_rows=64,
        config_batch_size=1,
        distance_backend="direct",
        graph_backend="csr",
    )
    with_bitset = run_binary(tmp_path, x, **common)
    without_bitset = run_binary(tmp_path, x, max_graph_mib=0.002, **common)

    assert int(with_bitset.metadata["fixed_eps_triangular"]) == 1
    assert int(with_bitset.metadata["fixed_eps_bitset"]) == 1
    assert int(with_bitset.metadata["fixed_eps_bitset_bytes"]) > 0
    assert int(without_bitset.metadata["fixed_eps_triangular"]) == 1
    assert int(without_bitset.metadata["fixed_eps_bitset"]) == 0
    assert int(without_bitset.metadata["fixed_eps_bitset_bytes"]) == 0
    assert int(without_bitset.metadata["edge_levels_materialized"]) == 0
    assert int(without_bitset.metadata["nnz"]) == 0
    assert np.array_equal(with_bitset.counts, without_bitset.counts)
    assert np.array_equal(with_bitset.core, without_bitset.core)
    for actual, expected in zip(without_bitset.labels, with_bitset.labels):
        assert_same_partition(actual, expected)
