from __future__ import annotations

import numpy as np
import pytest

from _cli import assert_same_partition, binary_available, run_binary, sklearn_reference


pytestmark = pytest.mark.skipif(not binary_available(), reason="CUDA test binary not built")


CASES = [
    (
        "one_cluster",
        np.array([[0.0, 0.0], [0.1, 0.0], [0.0, 0.1], [0.1, 0.1]], dtype=np.float32),
        0.25,
        2,
    ),
    (
        "two_clusters",
        np.array(
            [
                [0.0, 0.0],
                [0.1, 0.0],
                [0.0, 0.1],
                [4.0, 4.0],
                [4.1, 4.0],
                [4.0, 4.1],
            ],
            dtype=np.float32,
        ),
        0.25,
        2,
    ),
    (
        "all_noise",
        np.array([[0.0], [2.0], [4.0], [6.0]], dtype=np.float32),
        0.1,
        2,
    ),
    (
        "duplicates",
        np.array([[0.0], [0.0], [0.0], [2.0], [2.0], [2.0]], dtype=np.float32),
        1.0e-7,
        2,
    ),
    (
        "minpts_one",
        np.array([[0.0], [2.0], [4.0]], dtype=np.float32),
        1.0e-7,
        1,
    ),
    (
        "very_large_eps",
        np.array([[0.0], [10.0], [100.0], [1000.0]], dtype=np.float32),
        1.0e6,
        2,
    ),
]


@pytest.mark.parametrize("_name,x,eps,minpts", CASES)
def test_single_matches_sklearn(tmp_path, _name, x, eps, minpts):
    actual = run_binary(tmp_path, x, "seq", [eps], [minpts])
    expected_labels, expected_core = sklearn_reference(x, eps, minpts)
    assert np.array_equal(actual.core[0], expected_core)
    assert_same_partition(actual.labels[0], expected_labels)
    assert actual.metadata["implementation"] == "cuml_based"
    assert actual.metadata["generic_parameter_path"] == "1"


def test_multi_both_unsorted_repeated_preserves_original_order(tmp_path):
    x = np.array(
        [[0.0], [0.08], [0.16], [2.0], [2.08], [2.16], [8.0]], dtype=np.float32
    )
    eps = [0.25, 0.09, 0.17, 0.17]
    minpts = [4, 1, 3, 3]
    actual = run_binary(tmp_path, x, "multi_both", eps, minpts, batch_rows=3)
    for eps_index, eps_value in enumerate(eps):
        for minpts_index, minpts_value in enumerate(minpts):
            group = eps_index * len(minpts) + minpts_index
            expected_labels, expected_core = sklearn_reference(x, eps_value, minpts_value)
            assert np.array_equal(actual.core[group], expected_core)
            assert_same_partition(actual.labels[group], expected_labels)
    assert actual.metadata["parameter_order"] == "original"


def test_grid_one_by_one_equals_seq(tmp_path):
    x = np.array([[0.0, 0.0], [0.2, 0.0], [2.0, 2.0]], dtype=np.float32)
    sequential = run_binary(tmp_path, x, "seq", [0.3], [2])
    grid = run_binary(tmp_path, x, "multi_both", [0.3], [2])
    assert np.array_equal(grid.labels, sequential.labels)
    assert np.array_equal(grid.core, sequential.core)
    assert np.array_equal(grid.counts, sequential.counts)


def test_nonlegacy_five_by_six_grid_matches_sklearn(tmp_path):
    x = np.array(
        [[0.0], [0.08], [0.16], [2.0], [2.08], [2.16], [8.0]], dtype=np.float32
    )
    eps = [0.09, 0.17, 0.25, 1.0, 20.0]
    minpts = [1, 2, 3, 4, 5, 8]
    actual = run_binary(
        tmp_path,
        x,
        "multi_both",
        eps,
        minpts,
        batch_rows=3,
        config_batch_size=7,
    )
    for eps_index, eps_value in enumerate(eps):
        for minpts_index, minpts_value in enumerate(minpts):
            group = eps_index * len(minpts) + minpts_index
            expected_labels, expected_core = sklearn_reference(
                x, eps_value, minpts_value
            )
            assert np.array_equal(actual.core[group], expected_core)
            assert_same_partition(actual.labels[group], expected_labels)


@pytest.mark.parametrize("batch_rows", [1, 3, 8])
def test_row_batching_is_result_invariant(tmp_path, batch_rows):
    x = np.arange(9, dtype=np.float32).reshape(-1, 1) * np.float32(0.4)
    reference = run_binary(tmp_path, x, "seq", [0.41], [2], batch_rows=9)
    batched = run_binary(tmp_path, x, "seq", [0.41], [2], batch_rows=batch_rows)
    assert np.array_equal(batched.labels, reference.labels)
    assert np.array_equal(batched.core, reference.core)
    assert int(batched.metadata["batch_rows"]) == batch_rows


def test_distance_equal_to_eps_is_inclusive(tmp_path):
    x = np.array([[0.0], [1.0]], dtype=np.float32)
    result = run_binary(tmp_path, x, "seq", [1.0], [2])
    assert np.array_equal(result.core[0], [1, 1])
    assert np.array_equal(result.labels[0], [0, 0])
