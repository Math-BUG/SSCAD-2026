from __future__ import annotations

from pathlib import Path


CLUSTER_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CLUSTER_ROOT / "cuml_based"


def read(relative: str) -> str:
    return (PROJECT_ROOT / relative).read_text(encoding="utf-8")


def test_all_graph_backends_report_directed_off_diagonal_nnz():
    dispatch = read("src/dbscan_multi.cu")
    packed = read("src/packed_levels.cu")
    streaming = read("src/streaming_graph.cu")

    assert "inclusive_nnz - static_cast<unsigned long long>(n)" in dispatch
    for source, backend in ((packed, "packed"), (streaming, "streaming")):
        assert "const int inclusive_count" in source
        assert "inclusive_count < 1 || inclusive_count > n" in source
        assert "inclusive_count - 1" in source
        assert (
            f'"{backend} neighbor counts must contain one self-neighbor per point"'
            in source
        )


def test_sampled_nnz_estimate_rounds_up_before_saturation():
    dispatch = read("src/dbscan_multi.cu")
    estimate_begin = dispatch.index("const long double estimated_directed")
    estimate_end = dispatch.index("std::size_t free_bytes", estimate_begin)
    estimate = dispatch[estimate_begin:estimate_end]

    assert "std::ceil(estimated_directed)" in estimate
    assert "std::numeric_limits<std::int64_t>::max()" in estimate
