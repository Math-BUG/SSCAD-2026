"""CPU executable contract for the compact upper-triangular graph backend.

The production implementation is CUDA.  This model deliberately follows its
packed representation and batched consumers, then compares their externally
visible counts, core flags, connectivity, and border assignment with an
independent dense DBSCAN reference.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pytest


def _pair_count(n: int) -> int:
    if n < 1:
        raise ValueError("n must be positive")
    return n * (n - 1) // 2


def _upper_pair_index(row: int, column: int, n: int) -> int:
    assert 0 <= row < column < n
    prefix = row * (2 * n - row - 1) // 2
    return prefix + column - row - 1


def _pair_level_dtype(n_eps: int):
    """Mirror choose_pair_level_storage, including its no-edge sentinel."""
    if n_eps <= 0:
        raise ValueError("n_eps must be positive")
    if n_eps <= 255:
        return np.uint8
    if n_eps <= 65_535:
        return np.uint16
    return np.int32


def _tiled_upper_pairs(n: int, tile_side: int):
    for row_start in range(0, n, tile_side):
        row_end = min(n, row_start + tile_side)
        for column_start in range(row_start, n, tile_side):
            column_end = min(n, column_start + tile_side)
            for row in range(row_start, row_end):
                for column in range(column_start, column_end):
                    if row < column:
                        yield row, column


def _squared_distances(x: np.ndarray) -> np.ndarray:
    delta = x[:, None, :] - x[None, :, :]
    return np.sum(delta * delta, axis=2, dtype=np.float32)


def _find(parent: np.ndarray, point: int) -> int:
    while int(parent[point]) != point:
        parent[point] = parent[int(parent[point])]
        point = int(parent[point])
    return point


def _union(parent: np.ndarray, lhs: int, rhs: int) -> None:
    lhs_root = _find(parent, lhs)
    rhs_root = _find(parent, rhs)
    if lhs_root != rhs_root:
        parent[max(lhs_root, rhs_root)] = min(lhs_root, rhs_root)


def _dense_reference(
    distance_squared: np.ndarray,
    eps: np.ndarray,
    minpts: np.ndarray,
):
    """Independent DBSCAN reference in the caller's original parameter order."""
    n = len(distance_squared)
    counts = np.empty((len(eps), n), dtype=np.int32)
    labels = np.full((len(eps) * len(minpts), n), -1, dtype=np.int32)
    core = np.zeros_like(labels, dtype=np.uint8)

    for eps_index, eps_value in enumerate(eps):
        adjacency = distance_squared <= np.float32(eps_value * eps_value)
        counts[eps_index] = np.count_nonzero(adjacency, axis=1)
        for minpts_index, minpts_value in enumerate(minpts):
            group = eps_index * len(minpts) + minpts_index
            is_core = counts[eps_index] >= minpts_value
            core[group] = is_core

            roots = np.full(n, -1, dtype=np.int32)
            unseen = set(np.flatnonzero(is_core).tolist())
            while unseen:
                seed = min(unseen)
                unseen.remove(seed)
                stack = [seed]
                component: list[int] = []
                while stack:
                    point = stack.pop()
                    component.append(point)
                    for neighbor in np.flatnonzero(adjacency[point] & is_core):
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


def _packed_contract(
    distance_squared: np.ndarray,
    eps: np.ndarray,
    minpts: np.ndarray,
    *,
    tile_side: int,
    configuration_batch_size: int | None,
):
    """CPU equivalent of pack/count, connect, and in-place border kernels."""
    n = len(distance_squared)
    n_eps = len(eps)
    n_minpts = len(minpts)
    groups = n_eps * n_minpts

    # ParameterGrid uses stable ascending order and scatters every output back
    # to the caller's original order.
    eps_order = np.argsort(eps, kind="stable")
    minpts_order = np.argsort(minpts, kind="stable")
    sorted_eps = eps[eps_order]
    sorted_minpts = minpts[minpts_order]
    eps_squared = np.asarray(sorted_eps * sorted_eps, dtype=np.float32)

    level_dtype = _pair_level_dtype(n_eps)
    packed = np.empty(_pair_count(n), dtype=level_dtype)
    histogram = np.zeros((n_eps, n), dtype=np.int32)
    histogram[0] = 1  # implicit self-neighbor
    for row, column in _tiled_upper_pairs(n, tile_side):
        level = int(
            np.searchsorted(
                eps_squared, distance_squared[row, column], side="left"
            )
        )
        packed[_upper_pair_index(row, column, n)] = level
        if level < n_eps:
            histogram[level, row] += 1
            histogram[level, column] += 1

    sorted_counts = np.cumsum(histogram, axis=0, dtype=np.int32)
    core_limits = np.empty((n_eps, n), dtype=np.int32)
    for eps_index in range(n_eps):
        core_limits[eps_index] = np.searchsorted(
            sorted_minpts, sorted_counts[eps_index], side="right"
        )

    sorted_labels = np.full((groups, n), -1, dtype=np.int32)
    sorted_core = np.zeros((groups, n), dtype=np.uint8)
    batch_size = configuration_batch_size or groups
    sentinel = np.iinfo(np.int32).max

    for group_offset in range(0, groups, batch_size):
        batch_groups = min(batch_size, groups - group_offset)
        group_limit = group_offset + batch_groups
        parents_and_labels = np.tile(
            np.arange(n, dtype=np.int32), (batch_groups, 1)
        )

        # Connectivity consumes the cached level, never recomputing distance.
        for row, column in _tiled_upper_pairs(n, tile_side):
            level = int(packed[_upper_pair_index(row, column, n)])
            if level >= n_eps:
                continue
            first_eps = max(level, group_offset // n_minpts)
            last_eps = (group_limit - 1) // n_minpts
            for eps_index in range(first_eps, min(last_eps, n_eps - 1) + 1):
                eps_group_begin = eps_index * n_minpts
                minpts_begin = max(0, group_offset - eps_group_begin)
                minpts_end = min(n_minpts, group_limit - eps_group_begin)
                active_end = min(
                    minpts_end,
                    core_limits[eps_index, row],
                    core_limits[eps_index, column],
                )
                for minpts_index in range(minpts_begin, active_end):
                    local_group = (
                        eps_group_begin + minpts_index - group_offset
                    )
                    _union(parents_and_labels[local_group], row, column)

        for local_group in range(batch_groups):
            for point in range(n):
                parents_and_labels[local_group, point] = _find(
                    parents_and_labels[local_group], point
                )

        # Flattened parents are reused in-place as labels. Core entries remain
        # immutable root sources; only non-core entries receive atomic-min-like
        # border updates.
        for local_group in range(batch_groups):
            eps_index, minpts_index = divmod(
                group_offset + local_group, n_minpts
            )
            is_core = core_limits[eps_index] > minpts_index
            sorted_core[group_offset + local_group] = is_core
            parents_and_labels[local_group, ~is_core] = sentinel

        for row, column in _tiled_upper_pairs(n, tile_side):
            level = int(packed[_upper_pair_index(row, column, n)])
            if level >= n_eps:
                continue
            first_eps = max(level, group_offset // n_minpts)
            last_eps = (group_limit - 1) // n_minpts
            for eps_index in range(first_eps, min(last_eps, n_eps - 1) + 1):
                eps_group_begin = eps_index * n_minpts
                minpts_begin = max(0, group_offset - eps_group_begin)
                minpts_end = min(n_minpts, group_limit - eps_group_begin)
                row_limit = int(core_limits[eps_index, row])
                column_limit = int(core_limits[eps_index, column])
                border_begin = max(minpts_begin, min(row_limit, column_limit))
                border_end = min(minpts_end, max(row_limit, column_limit))
                row_is_core_side = row_limit > column_limit
                for minpts_index in range(border_begin, border_end):
                    local_group = (
                        eps_group_begin + minpts_index - group_offset
                    )
                    if row_is_core_side:
                        parents_and_labels[local_group, column] = min(
                            parents_and_labels[local_group, column],
                            parents_and_labels[local_group, row],
                        )
                    else:
                        parents_and_labels[local_group, row] = min(
                            parents_and_labels[local_group, row],
                            parents_and_labels[local_group, column],
                        )

        parents_and_labels[parents_and_labels == sentinel] = -1
        sorted_labels[group_offset:group_limit] = parents_and_labels

    counts = np.empty_like(sorted_counts)
    labels = np.empty_like(sorted_labels)
    core = np.empty_like(sorted_core)
    for sorted_eps_index, original_eps_index in enumerate(eps_order):
        counts[original_eps_index] = sorted_counts[sorted_eps_index]
        for sorted_minpts_index, original_minpts_index in enumerate(
            minpts_order
        ):
            sorted_group = sorted_eps_index * n_minpts + sorted_minpts_index
            original_group = (
                original_eps_index * n_minpts + original_minpts_index
            )
            labels[original_group] = sorted_labels[sorted_group]
            core[original_group] = sorted_core[sorted_group]

    return counts, labels, core, packed


def test_upper_pair_index_is_a_bijection_onto_compact_storage():
    for n in range(1, 129):
        indices = [
            _upper_pair_index(row, column, n)
            for row, column in combinations(range(n), 2)
        ]
        assert indices == list(range(_pair_count(n)))
        assert len(indices) == len(set(indices))

    # Exercise the uint64 arithmetic scale used by the CUDA implementation.
    n = 1_000_000
    assert _upper_pair_index(0, 1, n) == 0
    assert _upper_pair_index(n - 2, n - 1, n) == _pair_count(n) - 1


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize(
    ("tile_side", "configuration_batch_size"),
    [(1, 1), (2, 2), (4, 7), (32, None)],
)
def test_packed_counts_core_connect_and_border_match_dense_dbscan(
    seed, tile_side, configuration_batch_size
):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(11, 5)).astype(np.float32)
    distance_squared = _squared_distances(x)
    # Unsorted values and stable duplicates exercise ParameterGrid scattering.
    eps = np.asarray([1.4, 0.0, 0.65, 0.65, 3.0], dtype=np.float32)
    minpts = np.asarray([6, 1, 4, 2, 4], dtype=np.int32)

    expected = _dense_reference(distance_squared, eps, minpts)
    actual = _packed_contract(
        distance_squared,
        eps,
        minpts,
        tile_side=tile_side,
        configuration_batch_size=configuration_batch_size,
    )
    assert np.array_equal(actual[0], expected[0]), "neighbor counts differ"
    assert np.array_equal(actual[2], expected[2]), "core flags differ"
    assert np.array_equal(actual[1], expected[1]), "connect/border labels differ"


@pytest.mark.parametrize(
    ("n_eps", "expected_dtype"),
    [(255, np.uint8), (256, np.uint16)],
)
def test_no_edge_sentinel_storage_boundary_matches_full_grid(
    n_eps, expected_dtype
):
    x = np.asarray([[0.0], [0.2], [0.5], [1.0], [9.0]], dtype=np.float32)
    distance_squared = _squared_distances(x)
    # Descending input also verifies restoration of all 255/256 original rows.
    eps = np.linspace(0.0, 2.0, n_eps, dtype=np.float32)[::-1].copy()
    minpts = np.asarray([3, 1, 2], dtype=np.int32)

    expected = _dense_reference(distance_squared, eps, minpts)
    actual = _packed_contract(
        distance_squared,
        eps,
        minpts,
        tile_side=3,
        configuration_batch_size=17,
    )
    assert actual[3].dtype == np.dtype(expected_dtype)
    assert n_eps in actual[3]  # the far point creates the no-edge sentinel
    for actual_array, expected_array in zip(actual[:3], expected):
        assert np.array_equal(actual_array, expected_array)
