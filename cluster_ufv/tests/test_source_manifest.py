# Copyright 2026 SSCAD contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.util
from pathlib import Path


CLUSTER_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CLUSTER_ROOT / "cuml_based"
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "write_source_manifest.py"

SPEC = importlib.util.spec_from_file_location("write_source_manifest", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
manifest_module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(manifest_module)


def test_source_manifest_covers_cuda_runner_tests_and_submission():
    manifest = manifest_module.build_manifest(PROJECT_ROOT)
    paths = {entry["path"] for entry in manifest["files"]}

    assert {
        "cuml_based/src/neighborhood_tiled.cu",
        "cuml_based/src/neighborhood_cublas.cu",
        "cuml_based/scripts/submit_full_benchmark.sbatch",
        "cuml_based/tests/test_against_cuml.py",
        "dbscan_multi_baixo_nivel.cu",
        "run_dbscan_cluster.py",
        "tests/test_runner_contract.py",
    } <= paths
    assert manifest["file_count"] == len(paths)
    assert len(manifest["source_tree_sha256"]) == 64


def test_source_tree_hash_is_stable_across_manifest_generation():
    first = manifest_module.build_manifest(PROJECT_ROOT)
    second = manifest_module.build_manifest(PROJECT_ROOT)

    assert first["source_tree_sha256"] == second["source_tree_sha256"]
    assert first["files"] == second["files"]
