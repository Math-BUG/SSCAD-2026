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


def test_every_grid_slice_matches_individual_cuml_call(tmp_path):
    cupy = pytest.importorskip("cupy")
    cuml_cluster = pytest.importorskip("cuml.cluster")
    rng = np.random.default_rng(7)
    left = rng.normal(loc=(-2.0, 0.0), scale=0.08, size=(20, 2))
    right = rng.normal(loc=(2.0, 0.0), scale=0.08, size=(20, 2))
    x = np.asarray(np.vstack([left, right]), dtype=np.float32)
    eps = [0.15, 0.25, 0.5]
    minpts = [1, 3, 5, 8]
    actual = run_binary(tmp_path, x, "multi_both", eps, minpts, batch_rows=11)
    x_gpu = cupy.asarray(x)

    for eps_index, eps_value in enumerate(eps):
        for minpts_index, minpts_value in enumerate(minpts):
            model = cuml_cluster.DBSCAN(
                eps=float(eps_value), min_samples=int(minpts_value)
            ).fit(x_gpu)
            expected_labels = _to_numpy(model.labels_).astype(np.int32, copy=False)
            expected_core = np.zeros(len(x), dtype=np.int32)
            expected_core[
                _to_numpy(model.core_sample_indices_).astype(np.int64, copy=False)
            ] = 1
            group = eps_index * len(minpts) + minpts_index
            assert np.array_equal(actual.core[group], expected_core)
            assert_same_partition(actual.labels[group], expected_labels)
