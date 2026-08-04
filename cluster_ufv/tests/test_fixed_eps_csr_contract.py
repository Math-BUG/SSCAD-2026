from __future__ import annotations

from pathlib import Path


CLUSTER_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CLUSTER_ROOT / "cuml_based"


def read(relative: str) -> str:
    return (PROJECT_ROOT / relative).read_text(encoding="utf-8")


def test_csr_reuses_counts_for_scan_and_omits_fixed_eps_levels():
    dispatch = read("src/dbscan_multi.cu")

    assert "DeviceBuffer<int> degree" not in dispatch
    assert "max_eps_counts" in dispatch
    assert "scan_temp_storage_bytes_excluding_self" in dispatch
    assert "inclusive_scan_degrees_excluding_self" in dispatch
    assert "row_offsets.data() + n" in dispatch
    assert "result.workspace.edge_levels_materialized = !fixed_eps" in dispatch
    assert "fixed_eps\n      ? 0" in dispatch


def test_fixed_eps_direct_path_is_triangular_and_bitset_adaptive():
    header = read("include/internal.cuh")
    source = read("src/neighborhood.cu")
    dispatch = read("src/dbscan_multi.cu")

    assert "fixed_eps_pair_bitset_bytes" in header
    assert "launch_count_neighbors_fixed_eps_triangular_direct" in header
    assert "launch_build_adjacency_fixed_eps_triangular_direct" in header
    assert "upper_pair_index_fixed_eps" in source
    assert "row < column" in source
    assert "atomicAdd(counts + row, 1)" in source
    assert "atomicAdd(counts + column, 1)" in source
    assert "atomicOr(pair_bits" in source
    assert "build_fixed_eps_triangular_kernel<true>" in source
    assert "build_fixed_eps_triangular_kernel<false>" in source
    assert "fixed_eps_pair_bits.release()" in dispatch
    assert "result.workspace.fixed_eps_bitset" in dispatch


def test_csr_does_not_store_self_edges_or_zero_edge_levels():
    direct = read("src/neighborhood.cu")
    tiled = read("src/neighborhood_tiled.cu")
    cublas = read("src/neighborhood_cublas.cu")
    components = read("src/connected_components.cu")
    borders = read("src/border_assignment.cu")

    assert "if (column == row) { continue; }" in direct
    assert "(!Build || row != column)" in tiled
    assert "column != row && level < n_eps" in cublas
    for builder in (direct, tiled, cublas):
        assert "edge_levels != nullptr" in builder
    assert "edge_levels == nullptr ? 0" in components
    assert borders.count("edge_levels != nullptr") >= 2


def test_fixed_eps_telemetry_is_exposed_to_cli_and_runner():
    common = read("include/dbscan_common.cuh")
    main = read("src/main.cu")
    runner = (CLUSTER_ROOT / "run_dbscan_cluster.py").read_text(encoding="utf-8")

    for field in (
        "edge_levels_materialized",
        "fixed_eps_bitset_bytes",
        "fixed_eps_triangular",
        "fixed_eps_bitset",
    ):
        assert field in common
        assert f'" {field}="' in main
        assert f'"{field}"' in runner

