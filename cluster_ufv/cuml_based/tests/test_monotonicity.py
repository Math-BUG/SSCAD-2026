from __future__ import annotations

import numpy as np
import pytest

from _cli import binary_available, run_binary


pytestmark = pytest.mark.skipif(not binary_available(), reason="CUDA test binary not built")


def test_counts_and_core_are_monotone_in_sorted_parameter_order(tmp_path):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(33, 3)).astype(np.float32)
    eps = [0.2, 0.5, 1.0, 2.0]
    minpts = [1, 2, 5, 10]
    result = run_binary(tmp_path, x, "multi_both", eps, minpts, batch_rows=7)

    assert np.all(result.counts[:-1] <= result.counts[1:])
    for eps_index in range(len(eps)):
        masks = result.core[
            eps_index * len(minpts) : (eps_index + 1) * len(minpts)
        ]
        assert np.all(masks[1:] <= masks[:-1])


def test_dynamic_parameter_index_widths_and_generic_path(tmp_path):
    x = np.array([[0.0], [0.1], [1.0], [1.1]], dtype=np.float32)

    eps_257 = np.linspace(0.0, 1.2, 257, dtype=np.float32).tolist()
    eps_result = run_binary(tmp_path, x, "multi_eps", eps_257, [2], batch_rows=2)
    assert eps_result.metadata["edge_level_type"] == "uint16"
    assert eps_result.metadata["generic_parameter_path"] == "1"
    assert eps_result.labels.shape == (257, len(x))

    minpts_257 = list(range(1, 258))
    minpts_result = run_binary(
        tmp_path, x, "multi_minpts", [0.2], minpts_257, config_batch_size=17
    )
    assert minpts_result.metadata["core_limit_type"] == "uint16"
    assert minpts_result.metadata["generic_parameter_path"] == "1"
    assert minpts_result.labels.shape == (257, len(x))
