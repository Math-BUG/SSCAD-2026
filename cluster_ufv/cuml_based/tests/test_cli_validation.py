from __future__ import annotations

import subprocess

import numpy as np
import pytest

from _cli import binary_available, binary_path


pytestmark = pytest.mark.skipif(not binary_available(), reason="CUDA test binary not built")


@pytest.mark.parametrize(
    "tail",
    [
        ["multi_eps", "input", "labels", "core", "2", "1", "2", "0"],
        ["multi_minpts", "input", "labels", "core", "2", "1", "0.2", "-1"],
        ["seq", "input", "labels", "core", "2", "1", "nan", "2"],
        ["seq", "input", "labels", "core", "2", "1", "0.2", "0"],
    ],
)
def test_invalid_invocations_fail_with_a_message(tail):
    completed = subprocess.run([str(binary_path()), *tail], text=True, capture_output=True)
    assert completed.returncode != 0
    assert completed.stderr.strip()


def test_input_with_extra_bytes_is_rejected(tmp_path):
    input_path = tmp_path / "extra.bin"
    np.array([0.0, 1.0, 2.0], dtype=np.float32).tofile(input_path)
    command = [
        str(binary_path()),
        "seq",
        str(input_path),
        str(tmp_path / "labels.bin"),
        str(tmp_path / "core.bin"),
        "2",
        "1",
        "1.0",
        "2",
    ]
    completed = subprocess.run(command, text=True, capture_output=True)
    assert completed.returncode != 0
    assert "size mismatch" in completed.stderr
