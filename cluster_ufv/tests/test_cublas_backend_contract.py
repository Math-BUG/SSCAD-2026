# Copyright 2026 SSCAD contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path


CLUSTER_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CLUSTER_ROOT / "cuml_based"


def read(relative: str) -> str:
    return (PROJECT_ROOT / relative).read_text(encoding="utf-8")


def test_cublas_backend_is_built_and_linked():
    cmake = read("CMakeLists.txt")
    makefile = read("Makefile")

    assert "src/neighborhood_cublas.cu" in cmake
    assert "CUDA::cublas" in cmake
    assert "src/neighborhood_cublas.cu" in makefile
    assert "-lcublas" in makefile


def test_cublas_backend_uses_pedantic_fp32_batched_gemm():
    source = read("src/neighborhood_cublas.cu")

    assert "cublasGemmEx" in source
    assert "CUBLAS_COMPUTE_32F_PEDANTIC" in source
    assert "CUBLAS_PEDANTIC_MATH" in source
    assert "thread_local ThreadLocalCublasHandle" in source
    assert "kCublasDistanceMaxRows" in read("include/internal.cuh")
    assert "direct_squared_distance" in source
    assert "distance_squared < 0.0f" in source


def test_cublas_tile_respects_budget_and_reserves_library_workspace():
    dispatch = read("src/dbscan_multi.cu")

    assert "kCublasLibraryReserveBytes" in dispatch
    assert "choose_cublas_tile_rows" in dispatch
    assert "available_for_tile / bytes_per_row" in dispatch
    assert "cublas_dot_products.allocate(cublas_dot_items)" in dispatch
    assert "use_cublas ? kCublasLibraryReserveBytes : 0" in dispatch


def test_cublas_refinement_preserves_nonfinite_sentinel_and_upper_triangle():
    source = read("src/neighborhood_cublas.cu")

    assert "if (!isfinite(distance_squared)) { return n_eps; }" in source
    assert "row < column" in source
    assert ": n_eps;" in source


def test_cublas_exposes_rectangular_first_eps_tiles():
    header = read("include/internal.cuh")
    source = read("src/neighborhood_cublas.cu")

    assert "launch_first_eps_tile_cublas" in header
    assert "int column_start" in header
    assert "int column_count" in header
    assert "first_eps_items" in header
    assert "checked_elements(static_cast<std::size_t>(row_count)" in source
    assert "[row_count,column_count] byte layout" in source
    assert "n_eps as the sentinel" in header


def test_cublas_is_available_through_enum_cli_and_dispatch():
    common = read("include/dbscan_common.cuh")
    main = read("src/main.cu")
    dispatch = read("src/dbscan_multi.cu")

    assert "kCublas" in common
    assert 'return "cublas"' in common
    assert 'value == "cublas"' in main
    assert "launch_count_neighbors_cublas" in dispatch
    assert "launch_build_adjacency_cublas" in dispatch


def test_cluster_runner_and_submission_scripts_accept_cublas():
    runner = (CLUSTER_ROOT / "run_dbscan_cluster.py").read_text(encoding="utf-8")
    smoke = read("scripts/run_smoke_test.sh")
    worker = read("scripts/submit_benchmark.sbatch")
    full = read("scripts/submit_full_benchmark.sbatch")

    assert '("auto", "direct", "tiled", "cublas")' in runner
    assert 'resolved not in ("direct", "tiled", "cublas")' in runner
    for script in (smoke, worker, full):
        assert "auto|direct|tiled|cublas" in script
