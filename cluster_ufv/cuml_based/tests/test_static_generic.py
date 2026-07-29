from __future__ import annotations

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_main_path_has_no_exact_parameter_cardinality_specialization():
    sources = "\n".join(
        path.read_text(encoding="utf-8")
        for folder in ("include", "src")
        for path in (ROOT / folder).glob("*.cu*")
    )
    banned = [
        r"multi_eps3",
        r"eps3",
        r"n_eps\s*==\s*3",
        r"n_minpts\s*==\s*[234]\b",
        r"switch\s*\(\s*n_eps\s*\)",
        r"switch\s*\(\s*n_minpts\s*\)",
    ]
    for pattern in banned:
        assert not re.search(pattern, sources, flags=re.IGNORECASE), pattern


def test_runtime_parameter_vectors_are_present():
    public_header = (ROOT / "include" / "dbscan_multi.cuh").read_text(encoding="utf-8")
    assert "const float* eps_values" in public_header
    assert "int n_eps" in public_header
    assert "const int* minpts_values" in public_header
    assert "int n_minpts" in public_header
