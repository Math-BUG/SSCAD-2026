from __future__ import annotations

import ast
from pathlib import Path


CLUSTER_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CLUSTER_ROOT / "cuml_based"


def read(relative: str) -> str:
    return (PROJECT_ROOT / relative).read_text(encoding="utf-8")


def test_graph_backends_are_built_and_exposed_by_the_cli():
    common = read("include/dbscan_common.cuh")
    main = read("src/main.cu")

    assert "enum class GraphBackend" in common
    assert "kCsr" in common
    assert "kPacked" in common
    assert "kStreaming" in common
    assert "src/packed_levels.cu" in read("CMakeLists.txt")
    assert "src/packed_levels.cu" in read("Makefile")
    assert "src/streaming_graph.cu" in read("CMakeLists.txt")
    assert "src/streaming_graph.cu" in read("Makefile")
    assert '--graph-backend auto|csr|packed|streaming' in main
    assert 'std::getenv("DBSCAN_GRAPH_BACKEND")' in main
    assert '" graph_backend_requested="' in main
    assert '" graph_backend_resolved="' in main


def test_packed_cli_alias_storage_boundary_and_workspace_metadata():
    common = read("include/dbscan_common.cuh")
    main = read("src/main.cu")
    packed = read("src/packed_levels.cu")

    assert 'value == "packed" || value == "packed_levels"' in main
    assert "return GraphBackend::kPacked;" in main
    assert "choose_pair_level_storage" in common
    assert "if (n_eps <= 255)" in common
    assert "if (n_eps <= 65535)" in common
    assert "packed_levels[upper_pair_index(row, column, n)]" in packed
    assert "result.workspace.graph_backend = GraphBackend::kPacked;" in packed
    assert "choose_pair_level_storage(n_eps)" in packed
    assert "result.workspace.graph_bytes = graph_bytes;" in packed
    assert "result.workspace.config_batch_bytes" in packed
    assert "result.workspace.peak_bytes" in packed

    for metadata in (
        "graph_backend_requested",
        "graph_backend_resolved",
        "graph_selection_reason",
        "estimated_graph_density",
        "estimated_nnz",
        "graph_density_sampled_pairs",
        "graph_density_sampled_edges",
        "estimated_packed_graph_bytes",
        "estimated_csr_graph_bytes",
        "estimated_packed_peak_bytes",
        "estimated_csr_peak_bytes",
        "estimated_packed_distance_evaluations",
        "estimated_csr_distance_evaluations",
        "estimated_packed_fits",
        "estimated_csr_fits",
        "graph_mbytes",
        "edge_level_type",
        "edge_level_bytes",
        "edge_levels_materialized",
        "fixed_eps_bitset_bytes",
        "fixed_eps_triangular",
        "fixed_eps_bitset",
        "csr_count_and_sum_ms",
        "csr_scan_ms",
        "csr_adjacency_build_ms",
        "distance_autotune_direct_ms",
        "distance_autotune_tiled_ms",
        "distance_autotune_cublas_ms",
        "distance_autotune_sample_tiles",
        "distance_autotune_samples_per_candidate",
        "distance_autotune_cache_hit",
    ):
        assert f'" {metadata}="' in main


def test_auto_selector_can_choose_sparse_csr_packed_or_streaming_fallback():
    source = read("src/dbscan_multi.cu")
    policy = read("include/graph_backend_selection.cuh")
    selection_begin = source.index("GraphSelection select_graph_backend_auto")
    selection_end = source.index("int choose_cublas_tile_rows", selection_begin)
    selection = source[selection_begin:selection_end]

    assert "choose_graph_backend_from_estimates" in selection
    tiny = policy.index("input.n_rows < 64")
    ultra_sparse = policy.index(
        "input.density <= kUltraSparseGraphDensity"
    )
    sparse = policy.index("const bool sparse_csr_regime")
    sparse_preference = policy.index(
        "if (sparse_csr_regime && csr_has_no_distance_disadvantage)"
    )
    multi_minpts = policy.index("const bool large_multi_minpts")
    packed_preference = policy.index(
        "if (input.packed_fits && large_multi_minpts"
    )
    sparse_fallback = policy.index("if (sparse_csr_regime)", packed_preference)
    packed = policy.index("if (input.packed_fits)", sparse_fallback)
    csr_fallback = policy.index(
        "input.density <= kCsrFallbackGraphDensity"
    )
    assert (
        tiny
        < ultra_sparse
        < sparse
        < sparse_preference
        < multi_minpts
        < packed_preference
        < sparse_fallback
        < packed
        < csr_fallback
    )
    assert "input.n_eps == 1 && input.n_minpts > 1" in policy
    assert "input.n_rows >= kLargeMultiMinptsRows" in policy
    assert "packed_has_distance_advantage" in policy
    assert "packed_has_memory_headroom" in policy
    assert "csr_has_no_distance_disadvantage" in policy
    assert (
        "input.estimated_csr_distance_evaluations <=\n"
        "    input.estimated_packed_distance_evaluations" in policy
    )
    assert "GraphSelectionReason::kAutoMultiMinptsPacked" in policy
    assert "GraphSelectionReason::kAutoUltraSparseCsr" in policy
    assert "GraphSelectionReason::kAutoStreamingMemoryFallback" in policy
    assert "graph_cap_allows(packed_bytes, options)" in selection

    dispatch = source[source.index("switch (selected)") :]
    assert "case GraphBackend::kPacked:" in dispatch
    assert "run_dbscan_grid_packed" in dispatch
    assert "case GraphBackend::kStreaming:" in dispatch
    assert "case GraphBackend::kCsr:" in dispatch
    assert "result.workspace.estimated_graph_density = selection.density;" in dispatch
    assert "result.workspace.estimated_nnz = selection.estimated_nnz;" in dispatch
    assert "result.workspace.graph_selection_reason = selection.reason;" in dispatch
    assert "selection.sampled_pairs" in dispatch
    assert "selection.estimated_packed_distance_evaluations" in dispatch


def test_runner_persists_graph_backend_and_high_dimension_defaults():
    path = CLUSTER_ROOT / "run_dbscan_cluster.py"
    source = path.read_text(encoding="utf-8")
    ast.parse(source)

    assert 'choices=("auto", "csr", "packed", "streaming")' in source
    assert '"graph_backend_requested"' in source
    for mode in ("multi_eps", "multi_minpts", "multi_both"):
        assert f'"graph_backend_resolved_{mode}"' in source
    for dimensions in (64, 128, 256):
        assert f'"heterogeneous_blobs_{dimensions}d"' in source
        assert f'"dense_blobs_{dimensions}d"' in source


def test_cluster_entrypoints_validate_and_forward_graph_backend():
    smoke = read("scripts/run_smoke_test.sh")
    worker = read("scripts/submit_benchmark.sbatch")
    full = read("scripts/submit_full_benchmark.sbatch")

    for script in (smoke, worker, full):
        assert "DBSCAN_GRAPH_BACKEND" in script
        assert "auto|csr|packed|streaming" in script
    assert "--graph-backend packed" in smoke
    assert "--graph-backend streaming" in smoke
    assert '--graph-backend "${GRAPH_BACKEND}"' in worker
    assert '--graph-backend "${DBSCAN_GRAPH_BACKEND}"' in full
