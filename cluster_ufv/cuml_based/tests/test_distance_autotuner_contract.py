"""Static contracts for the robust packed/streaming distance autotuner.

The production selector measures CUDA kernels, so these checks lock down the
noise-control policy even on validation hosts without a GPU.
"""

from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def read(relative: str) -> str:
    return (PROJECT_ROOT / relative).read_text(encoding="utf-8")


def test_autotuner_uses_robust_interleaved_multi_tile_samples():
    source = read("src/streaming_graph.cu")

    assert "constexpr int kAutotuneRepetitions = 5;" in source
    assert "std::vector<AutotuneSample> make_autotune_samples" in source
    assert "n >= 2 * sample_side" in source
    assert "n >= 3 * sample_side" in source
    assert "median_elapsed(candidates[0].elapsed_ms)" in source
    assert "std::sort(values.begin(), values.end());" in source
    assert "(repetition + candidate_offset) % candidate_count" in source


def test_autotuner_has_deterministic_five_percent_hysteresis():
    source = read("src/streaming_graph.cu")

    assert "constexpr float kAutotuneRelativeTolerance = 0.05f;" in source
    assert "fastest * (1.0f + kAutotuneRelativeTolerance)" in source
    direct = source.index("decision.direct_median_ms <= accepted")
    tiled = source.index("decision.tiled_median_ms <= accepted", direct)
    cublas = source.index(
        "decision.backend = DistanceBackend::kCublas;", tiled
    )
    assert direct < tiled < cublas


def test_candidate_timings_are_exposed_and_preserved_in_the_cache():
    header = read("include/streaming_graph.cuh")
    source = read("src/streaming_graph.cu")

    for field in (
        "direct_median_ms",
        "tiled_median_ms",
        "cublas_median_ms",
        "sample_tiles",
        "timing_samples_per_candidate",
        "cache_hit",
    ):
        assert field in header
    assert "AutotuneDecision" in source
    assert "find_cached_decision" in source
    assert "result.cache_hit = true;" in source

