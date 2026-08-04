"""Executable CPU contract for the future CSR-free streaming graph.

The production implementation is CUDA.  This small model locks down the
three-pass semantics that a tiled implementation must preserve.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pytest


def _upper_triangle_pairs(n: int, tile_size: int):
    tiles = (n + tile_size - 1) // tile_size
    for row_tile in range(tiles):
        row_begin = row_tile * tile_size
        row_end = min(n, row_begin + tile_size)
        for column_tile in range(row_tile, tiles):
            column_begin = column_tile * tile_size
            column_end = min(n, column_begin + tile_size)
            for row in range(row_begin, row_end):
                start = max(row + 1, column_begin) if row_tile == column_tile else column_begin
                for column in range(start, column_end):
                    yield row, column


def _find(parent: np.ndarray, point: int) -> int:
    while parent[point] != point:
        parent[point] = parent[parent[point]]
        point = int(parent[point])
    return point


def _union(parent: np.ndarray, lhs: int, rhs: int) -> None:
    lhs_root = _find(parent, lhs)
    rhs_root = _find(parent, rhs)
    if lhs_root != rhs_root:
        higher = max(lhs_root, rhs_root)
        lower = min(lhs_root, rhs_root)
        parent[higher] = lower


def _dense_oracle(distance_squared: np.ndarray, eps_squared: np.ndarray, minpts: np.ndarray):
    n = len(distance_squared)
    n_eps = len(eps_squared)
    n_minpts = len(minpts)
    counts = np.count_nonzero(
        distance_squared[None, :, :] <= eps_squared[:, None, None], axis=2
    ).astype(np.int32)
    labels = np.full((n_eps * n_minpts, n), -1, dtype=np.int32)
    core = np.zeros_like(labels, dtype=np.uint8)

    for eps_index, threshold in enumerate(eps_squared):
        adjacency = distance_squared <= threshold
        for minpts_index, minpts_value in enumerate(minpts):
            group = eps_index * n_minpts + minpts_index
            is_core = counts[eps_index] >= minpts_value
            core[group] = is_core

            # Independent connected-component oracle: depth-first traversal
            # over the dense core-only graph, with minimum vertex as root.
            roots = np.full(n, -1, dtype=np.int32)
            unseen = set(np.flatnonzero(is_core).tolist())
            while unseen:
                seed = min(unseen)
                stack = [seed]
                component = []
                unseen.remove(seed)
                while stack:
                    point = stack.pop()
                    component.append(point)
                    neighbors = np.flatnonzero(adjacency[point] & is_core)
                    for neighbor in neighbors:
                        neighbor = int(neighbor)
                        if neighbor in unseen:
                            unseen.remove(neighbor)
                            stack.append(neighbor)
                root = min(component)
                roots[component] = root
                labels[group, component] = root

            for point in np.flatnonzero(~is_core):
                adjacent_core = np.flatnonzero(adjacency[point] & is_core)
                if len(adjacent_core):
                    labels[group, point] = int(np.min(roots[adjacent_core]))

    return counts, labels, core


def _streaming_contract(
    distance_squared: np.ndarray,
    eps_squared: np.ndarray,
    minpts: np.ndarray,
    tile_size: int,
    configuration_batch_size: int | None = None,
):
    n = len(distance_squared)
    n_eps = len(eps_squared)
    n_minpts = len(minpts)
    groups = n_eps * n_minpts

    # Pass A: the diagonal is implicit; every other pair is observed once and
    # contributes symmetrically to the histogram.
    histogram = np.zeros((n_eps, n), dtype=np.int32)
    histogram[0] = 1
    for lhs, rhs in _upper_triangle_pairs(n, tile_size):
        level = int(np.searchsorted(eps_squared, distance_squared[lhs, rhs], side="left"))
        if level < n_eps:
            histogram[level, lhs] += 1
            histogram[level, rhs] += 1
    counts = np.cumsum(histogram, axis=0, dtype=np.int32)
    core_limits = np.empty((n_eps, n), dtype=np.int32)
    for eps_index in range(n_eps):
        for point in range(n):
            core_limits[eps_index, point] = np.searchsorted(
                minpts, counts[eps_index, point], side="right"
            )

    sentinel = np.iinfo(np.int32).max
    labels = np.full((groups, n), -1, dtype=np.int32)
    core = np.zeros((groups, n), dtype=np.uint8)
    batch_size = configuration_batch_size or groups
    for group_offset in range(0, groups, batch_size):
        batch_groups = min(batch_size, groups - group_offset)

        # Pass B: this configuration batch persists across every spatial tile.
        parents = np.tile(np.arange(n, dtype=np.int32), (batch_groups, 1))
        for lhs, rhs in _upper_triangle_pairs(n, tile_size):
            level = int(
                np.searchsorted(eps_squared, distance_squared[lhs, rhs], side="left")
            )
            for local_group in range(batch_groups):
                global_group = group_offset + local_group
                eps_index, minpts_index = divmod(global_group, n_minpts)
                if level <= eps_index:
                    limit = min(
                        core_limits[eps_index, lhs],
                        core_limits[eps_index, rhs],
                    )
                    if minpts_index < limit:
                        _union(parents[local_group], lhs, rhs)
        for local_group in range(batch_groups):
            for point in range(n):
                parents[local_group, point] = _find(parents[local_group], point)

        # Pass C: roots are now final. A border uses the minimum adjacent root
        # and is never inserted into Union-Find.
        batch_labels = np.full((batch_groups, n), sentinel, dtype=np.int32)
        batch_core = np.zeros((batch_groups, n), dtype=np.uint8)
        for local_group in range(batch_groups):
            global_group = group_offset + local_group
            eps_index, minpts_index = divmod(global_group, n_minpts)
            is_core = core_limits[eps_index] > minpts_index
            batch_core[local_group] = is_core
            batch_labels[local_group, is_core] = parents[local_group, is_core]

        for lhs, rhs in _upper_triangle_pairs(n, tile_size):
            level = int(
                np.searchsorted(eps_squared, distance_squared[lhs, rhs], side="left")
            )
            for local_group in range(batch_groups):
                global_group = group_offset + local_group
                eps_index, minpts_index = divmod(global_group, n_minpts)
                if level > eps_index:
                    continue
                lhs_is_core = core_limits[eps_index, lhs] > minpts_index
                rhs_is_core = core_limits[eps_index, rhs] > minpts_index
                if lhs_is_core and not rhs_is_core:
                    batch_labels[local_group, rhs] = min(
                        batch_labels[local_group, rhs], parents[local_group, lhs]
                    )
                elif rhs_is_core and not lhs_is_core:
                    batch_labels[local_group, lhs] = min(
                        batch_labels[local_group, lhs], parents[local_group, rhs]
                    )

        batch_labels[batch_labels == sentinel] = -1
        labels[group_offset : group_offset + batch_groups] = batch_labels
        core[group_offset : group_offset + batch_groups] = batch_core

    return counts, labels, core


def _squared_distances(x: np.ndarray) -> np.ndarray:
    delta = x[:, None, :] - x[None, :, :]
    return np.sum(delta * delta, axis=2, dtype=np.float32)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("tile_size", [1, 2, 3, 8, 32])
def test_three_pass_upper_triangle_matches_dense_oracle(seed, tile_size):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(9, 4)).astype(np.float32)
    distance_squared = _squared_distances(x)
    eps = np.asarray([0.0, 0.45, 0.45, 1.3, 3.0], dtype=np.float32)
    minpts = np.asarray([1, 2, 4, 4, 9], dtype=np.int32)

    expected = _dense_oracle(distance_squared, eps * eps, minpts)
    actual = _streaming_contract(distance_squared, eps * eps, minpts, tile_size)
    for actual_array, expected_array in zip(actual, expected):
        assert np.array_equal(actual_array, expected_array)


def test_pair_tiles_cover_every_unordered_pair_once():
    for n in range(1, 18):
        expected = list(combinations(range(n), 2))
        for tile_size in range(1, n + 3):
            actual = list(_upper_triangle_pairs(n, tile_size))
            assert sorted(actual) == expected
            assert len(actual) == len(set(actual))


@pytest.mark.parametrize("configuration_batch_size", [1, 2, 7, 64])
def test_configuration_batches_preserve_the_grid(configuration_batch_size):
    rng = np.random.default_rng(2026)
    x = rng.normal(size=(13, 5)).astype(np.float32)
    distance_squared = _squared_distances(x)
    eps = np.asarray([0.0, 0.7, 1.4, 3.0], dtype=np.float32)
    minpts = np.asarray([1, 3, 6], dtype=np.int32)

    expected = _dense_oracle(distance_squared, eps * eps, minpts)
    actual = _streaming_contract(
        distance_squared,
        eps * eps,
        minpts,
        tile_size=4,
        configuration_batch_size=configuration_batch_size,
    )
    for actual_array, expected_array in zip(actual, expected):
        assert np.array_equal(actual_array, expected_array)


def test_components_and_ambiguous_border_cross_tile_boundaries():
    x = np.asarray(
        [
            [-0.9, 0.0],
            [-1.7, 0.0],
            [-1.75, 0.15],
            [-1.75, -0.15],
            [0.9, 0.0],
            [1.7, 0.0],
            [1.75, 0.15],
            [1.75, -0.15],
            [0.0, 0.0],
        ],
        dtype=np.float32,
    )
    distance_squared = _squared_distances(x)
    eps_squared = np.asarray([1.0], dtype=np.float32)
    minpts = np.asarray([4], dtype=np.int32)

    expected = _dense_oracle(distance_squared, eps_squared, minpts)
    actual = _streaming_contract(distance_squared, eps_squared, minpts, tile_size=3)
    for actual_array, expected_array in zip(actual, expected):
        assert np.array_equal(actual_array, expected_array)

    _, labels, core = actual
    assert core[0, -1] == 0
    assert labels[0, -1] != -1
    assert labels[0, 0] != labels[0, 4]
    assert labels[0, -1] == min(labels[0, 0], labels[0, 4])


def test_border_selects_minimum_final_root_not_minimum_neighbor_id():
    # Two four-vertex core cliques have roots 0 and 1.  Border 9 sees only
    # vertices 8 and 3.  Choosing the smaller adjacent vertex (3) would select
    # root 1, while the contract requires the smaller *final root*, namely 0.
    n = 10
    distance_squared = np.full((n, n), 4.0, dtype=np.float32)
    np.fill_diagonal(distance_squared, 0.0)
    for component in ([0, 6, 7, 8], [1, 2, 3, 4]):
        for lhs, rhs in combinations(component, 2):
            distance_squared[lhs, rhs] = 0.25
            distance_squared[rhs, lhs] = 0.25
    for neighbor in (8, 3):
        distance_squared[9, neighbor] = 0.25
        distance_squared[neighbor, 9] = 0.25

    eps_squared = np.asarray([1.0], dtype=np.float32)
    minpts = np.asarray([4], dtype=np.int32)
    expected = _dense_oracle(distance_squared, eps_squared, minpts)
    actual = _streaming_contract(distance_squared, eps_squared, minpts, tile_size=3)
    for actual_array, expected_array in zip(actual, expected):
        assert np.array_equal(actual_array, expected_array)

    _, labels, core = actual
    assert core[0, 9] == 0
    assert labels[0, 3] == 1
    assert labels[0, 8] == 0
    assert min(3, 8) == 3
    assert labels[0, 9] == 0
