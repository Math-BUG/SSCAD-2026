from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from _cli import (
    assert_same_partition,
    binary_available,
    run_binary,
    sklearn_reference,
)


SOURCE_ROOT = Path(__file__).resolve().parents[1]


def test_union_find_and_component_reuse_contracts_are_present():
    union_find = (SOURCE_ROOT / "include" / "union_find.cuh").read_text(
        encoding="utf-8"
    )
    components = (SOURCE_ROOT / "src" / "connected_components.cu").read_text(
        encoding="utf-8"
    )
    packed = (SOURCE_ROOT / "src" / "packed_levels.cu").read_text(
        encoding="utf-8"
    )
    borders = (SOURCE_ROOT / "src" / "border_assignment.cu").read_text(
        encoding="utf-8"
    )

    assert "grandparent" in union_find
    assert "atomicCAS(parent + base + current, next, grandparent)" in union_find
    assert "if (column <= row)" in components
    assert "cudaMemcpyDeviceToDevice" in components
    assert "reused_previous_eps" in components
    assert "cudaMemcpyDeviceToDevice" in packed
    assert "reused_previous_eps" in packed
    assert "assign_eps_segment_kernel" in borders


@pytest.mark.skipif(not binary_available(), reason="CUDA test binary not built")
@pytest.mark.parametrize("graph_backend", ["csr", "packed"])
def test_fused_minpts_and_incremental_eps_match_independent_batches(
    tmp_path, graph_backend
):
    # Several points become core as eps grows, and the two dense regions merge
    # only at a larger eps.  An unsorted parameter order additionally checks
    # that internal monotone reuse does not leak into the public group order.
    x = np.asarray(
        [
            [0.00],
            [0.04],
            [0.09],
            [0.40],
            [0.45],
            [0.51],
            [1.10],
            [2.80],
            [2.84],
            [2.91],
            [3.30],
            [5.50],
        ],
        dtype=np.float32,
    )
    eps = [0.55, 0.051, 1.25, 0.12]
    minpts = [5, 1, 4, 2, 3]
    groups = len(eps) * len(minpts)
    independent_dir = tmp_path / f"{graph_backend}_independent"
    reused_dir = tmp_path / f"{graph_backend}_reused"
    independent_dir.mkdir()
    reused_dir.mkdir()

    independent = run_binary(
        independent_dir,
        x,
        "multi_both",
        eps,
        minpts,
        config_batch_size=1,
        distance_backend="direct",
        graph_backend=graph_backend,
    )
    reused = run_binary(
        reused_dir,
        x,
        "multi_both",
        eps,
        minpts,
        config_batch_size=groups,
        distance_backend="direct",
        graph_backend=graph_backend,
    )

    assert np.array_equal(reused.core, independent.core)
    assert np.array_equal(reused.labels, independent.labels)

    for eps_index, eps_value in enumerate(eps):
        for minpts_index, minpts_value in enumerate(minpts):
            group = eps_index * len(minpts) + minpts_index
            expected_labels, expected_core = sklearn_reference(
                x, eps_value, minpts_value
            )
            assert np.array_equal(reused.core[group], expected_core)
            assert_same_partition(reused.labels[group], expected_labels)


@pytest.mark.skipif(not binary_available(), reason="CUDA test binary not built")
@pytest.mark.parametrize("graph_backend", ["csr", "packed"])
def test_partial_configuration_batch_reuse_is_result_invariant(
    tmp_path, graph_backend
):
    x = (
        np.asarray(
            [0.0, 0.08, 0.16, 0.7, 0.78, 0.86, 2.0, 2.08, 5.0],
            dtype=np.float32,
        )
        .reshape(-1, 1)
    )
    eps = [0.09, 0.18, 0.8, 3.1]
    minpts = [1, 2, 3, 4, 6]
    groups = len(eps) * len(minpts)
    full_dir = tmp_path / f"{graph_backend}_full"
    partial_dir = tmp_path / f"{graph_backend}_partial"
    full_dir.mkdir()
    partial_dir.mkdir()

    full = run_binary(
        full_dir,
        x,
        "multi_both",
        eps,
        minpts,
        config_batch_size=groups,
        distance_backend="direct",
        graph_backend=graph_backend,
    )
    partial = run_binary(
        partial_dir,
        x,
        "multi_both",
        eps,
        minpts,
        # Seven crosses an eps boundary and makes only a suffix of the next
        # segment eligible to reuse its predecessor.
        config_batch_size=7,
        distance_backend="direct",
        graph_backend=graph_backend,
    )

    assert np.array_equal(partial.core, full.core)
    assert np.array_equal(partial.labels, full.labels)
