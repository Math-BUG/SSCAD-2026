from __future__ import annotations

import numpy as np
import pytest

from _cli import binary_available, run_binary


pytestmark = pytest.mark.skipif(not binary_available(), reason="CUDA test binary not built")


def test_border_reachable_from_two_components_never_merges_them(tmp_path):
    # Dense satellites make the endpoints core. q=(0,0) reaches both endpoint
    # cores but has too few neighbors to be core itself.
    x = np.array(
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
    result = run_binary(tmp_path, x, "seq", [1.0], [4])
    labels, core = result.labels[0], result.core[0]
    assert core[-1] == 0
    assert labels[-1] != -1
    assert labels[0] != labels[4]
    assert labels[-1] in {labels[0], labels[4]}
