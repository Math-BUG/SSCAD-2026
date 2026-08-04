#!/usr/bin/env python3
# Copyright 2026 SSCAD contributors
# SPDX-License-Identifier: Apache-2.0
"""Write a deterministic SHA-256 manifest for the SSCAD benchmark sources."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


EXCLUDED_DIRECTORY_NAMES = {
    ".pytest_cache",
    "__pycache__",
    "build",
    "logs",
    "outputs",
    "results",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_candidates(project_dir: Path) -> Iterable[Path]:
    cluster_dir = project_dir.parent
    for relative in (
        "CMakeLists.txt",
        "LICENSE",
        "Makefile",
        "README.md",
        "THIRD_PARTY_NOTICES.md",
        "requirements-test.txt",
    ):
        yield project_dir / relative

    for directory_name in ("docs", "include", "scripts", "src", "tests"):
        directory = project_dir / directory_name
        if not directory.is_dir():
            continue
        for candidate in directory.rglob("*"):
            if (
                candidate.is_file()
                and not any(
                    part in EXCLUDED_DIRECTORY_NAMES
                    or part.startswith(".pytest-")
                    for part in candidate.relative_to(project_dir).parts
                )
                and candidate.suffix not in {".pyc", ".pyo"}
            ):
                yield candidate

    for relative in (
        "README.md",
        "datasets_sinteticos.py",
        "dbscan_multi_baixo_nivel.cu",
        "requirements_cluster.txt",
        "requirements_cuml_cluster.txt",
        "run_dbscan_cluster.py",
        "setup_venv_cluster.sh",
    ):
        yield cluster_dir / relative

    cluster_tests = cluster_dir / "tests"
    if cluster_tests.is_dir():
        for candidate in cluster_tests.rglob("*.py"):
            if candidate.is_file() and "__pycache__" not in candidate.parts:
                yield candidate


def build_manifest(project_dir: Path) -> dict[str, object]:
    project_dir = project_dir.resolve()
    cluster_dir = project_dir.parent
    required = (
        project_dir / "CMakeLists.txt",
        project_dir / "src" / "dbscan_multi.cu",
        project_dir / "scripts" / "submit_full_benchmark.sbatch",
        cluster_dir / "run_dbscan_cluster.py",
        cluster_dir / "dbscan_multi_baixo_nivel.cu",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "required SSCAD source files are missing: " + ", ".join(missing)
        )

    unique_candidates = sorted(
        {path.resolve() for path in source_candidates(project_dir) if path.is_file()},
        key=lambda path: path.relative_to(cluster_dir).as_posix(),
    )
    files: list[dict[str, object]] = []
    tree_digest = hashlib.sha256()
    for path in unique_candidates:
        relative = path.relative_to(cluster_dir).as_posix()
        digest = sha256_file(path)
        size = path.stat().st_size
        files.append({"path": relative, "sha256": digest, "size": size})
        tree_digest.update(relative.encode("utf-8"))
        tree_digest.update(b"\0")
        tree_digest.update(digest.encode("ascii"))
        tree_digest.update(b"\0")
        tree_digest.update(str(size).encode("ascii"))
        tree_digest.update(b"\n")

    return {
        "schema": 1,
        "algorithm": "sha256",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_root": str(cluster_dir),
        "file_count": len(files),
        "source_tree_sha256": tree_digest.hexdigest(),
        "files": files,
    }


def write_manifest(manifest: dict[str, object], output: Path) -> None:
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(output)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = build_manifest(args.project_dir)
    write_manifest(manifest, args.output)
    print(manifest["source_tree_sha256"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
