from __future__ import annotations

import os
import subprocess

import numpy as np
import pytest

from _cli import binary_available, binary_path, parse_stdout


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


def test_unknown_distance_backend_is_rejected():
    command = [
        str(binary_path()),
        "seq",
        "input",
        "labels",
        "core",
        "2",
        "1",
        "1.0",
        "2",
        "--distance-backend",
        "unknown",
    ]
    completed = subprocess.run(command, text=True, capture_output=True)
    assert completed.returncode != 0
    assert "distance backend" in completed.stderr


def test_unknown_graph_backend_is_rejected():
    command = [
        str(binary_path()),
        "seq",
        "input",
        "labels",
        "core",
        "2",
        "1",
        "1.0",
        "2",
        "--graph-backend",
        "unknown",
    ]
    completed = subprocess.run(command, text=True, capture_output=True)
    assert completed.returncode != 0
    assert "graph backend" in completed.stderr


def test_invalid_distance_backend_environment_is_rejected(monkeypatch):
    monkeypatch.setenv("DBSCAN_DISTANCE_BACKEND", "unknown")
    command = [
        str(binary_path()),
        "seq",
        "input",
        "labels",
        "core",
        "2",
        "1",
        "1.0",
        "2",
    ]
    completed = subprocess.run(
        command, text=True, capture_output=True, env=os.environ.copy()
    )
    assert completed.returncode != 0
    assert "DBSCAN_DISTANCE_BACKEND" in completed.stderr


def test_invalid_graph_backend_environment_is_rejected(monkeypatch):
    monkeypatch.setenv("DBSCAN_GRAPH_BACKEND", "unknown")
    command = [
        str(binary_path()),
        "seq",
        "input",
        "labels",
        "core",
        "2",
        "1",
        "1.0",
        "2",
    ]
    completed = subprocess.run(
        command, text=True, capture_output=True, env=os.environ.copy()
    )
    assert completed.returncode != 0
    assert "DBSCAN_GRAPH_BACKEND" in completed.stderr


def test_cli_distance_backend_overrides_environment(tmp_path, monkeypatch):
    input_path = tmp_path / "points.bin"
    np.asarray([[0.0], [1.0]], dtype=np.float32).tofile(input_path)
    monkeypatch.setenv("DBSCAN_DISTANCE_BACKEND", "invalid")
    command = [
        str(binary_path()),
        "seq",
        str(input_path),
        str(tmp_path / "labels.bin"),
        str(tmp_path / "core.bin"),
        "2",
        "1",
        "1.0",
        "1",
        "--distance-backend",
        "tiled",
        "--no-warmup",
    ]
    completed = subprocess.run(
        command, text=True, capture_output=True, env=os.environ.copy()
    )
    assert completed.returncode == 0, completed.stderr
    metadata = parse_stdout(completed.stdout)
    assert metadata["distance_backend_requested"] == "tiled"
    assert metadata["distance_backend_resolved"] == "tiled"


def test_cli_graph_backend_overrides_environment(tmp_path, monkeypatch):
    input_path = tmp_path / "points.bin"
    np.asarray([[0.0], [1.0]], dtype=np.float32).tofile(input_path)
    monkeypatch.setenv("DBSCAN_GRAPH_BACKEND", "invalid")
    command = [
        str(binary_path()),
        "seq",
        str(input_path),
        str(tmp_path / "labels.bin"),
        str(tmp_path / "core.bin"),
        "2",
        "1",
        "1.0",
        "1",
        "--graph-backend",
        "csr",
        "--no-warmup",
    ]
    completed = subprocess.run(
        command, text=True, capture_output=True, env=os.environ.copy()
    )
    assert completed.returncode == 0, completed.stderr
    metadata = parse_stdout(completed.stdout)
    assert metadata["graph_backend_requested"] == "csr"
    assert metadata["graph_backend_resolved"] == "csr"


def test_legacy_backend_flag_keeps_selecting_csr(tmp_path):
    input_path = tmp_path / "points.bin"
    np.asarray([[0.0], [1.0]], dtype=np.float32).tofile(input_path)
    command = [
        str(binary_path()),
        "seq",
        str(input_path),
        str(tmp_path / "labels.bin"),
        str(tmp_path / "core.bin"),
        "2",
        "1",
        "1.0",
        "1",
        "--backend",
        "csr",
        "--no-warmup",
    ]
    completed = subprocess.run(command, text=True, capture_output=True)
    assert completed.returncode == 0, completed.stderr
    metadata = parse_stdout(completed.stdout)
    assert metadata["requested_backend"] == "csr"
    assert metadata["graph_backend_requested"] == "csr"
    assert metadata["graph_backend_resolved"] == "csr"
