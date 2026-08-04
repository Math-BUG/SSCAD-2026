#!/usr/bin/env python3
"""Run the CUDA DBSCAN benchmark on a SLURM/GPU cluster.

This runner intentionally does not require Jupyter. By default it compiles the
CUDA source stored next to this script and imports the synthetic dataset helpers
from the same folder. Notebook extraction is kept as a fallback for
compatibility.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import make_blobs, make_circles, make_moons
from sklearn.neighbors import NearestNeighbors


DEFAULT_DATASETS = [
    "heterogeneous_blobs_2d",
    "heterogeneous_blobs_4d",
    "heterogeneous_blobs_12d",
    "heterogeneous_blobs_14d",
    "heterogeneous_blobs_16d",
    "heterogeneous_blobs_20d",
    "heterogeneous_blobs_32d",
    "heterogeneous_blobs_64d",
    "heterogeneous_blobs_128d",
    "heterogeneous_blobs_256d",
    "dense_blobs_2d",
    "dense_blobs_12d",
    "dense_blobs_14d",
    "dense_blobs_16d",
    "dense_blobs_32d",
    "dense_blobs_64d",
    "dense_blobs_128d",
    "dense_blobs_256d",
    "spiral_2d",
    "spiral_12d",
    "spiral_14d",
    "spiral_16d",
    "moons_10d",
    "moons_12d",
    "moons_14d",
    "moons_16d",
    "rings_10d",
    "rings_12d",
    "rings_14d",
    "rings_16d",
]

IMPLEMENTATION_CHOICES = ("experimental", "cuml_based", "all")
BENCHMARK_MODES = ("multi_eps", "multi_minpts", "multi_both")
KERNEL_OUTPUT_RETENTION_MODES = ("none", "multi_minpts")
TIMING_PHASES = (
    "neighborhood",
    "core_marking",
    "graph_or_union",
    "border_assignment",
)
CHECKPOINT_SCHEMA_VERSION = 9

CUML_BASED_WORKSPACE_FIELDS = (
    "graph_selection_reason",
    "batch_rows",
    "config_batch_size",
    "num_batches",
    "nnz",
    "avg_degree",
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
    "memory_budget_bytes",
    "workspace_bytes",
    "distance_tile_rows",
    "distance_tile_columns",
    "distance_feature_tile",
    "distance_workspace_bytes",
    "edge_level_bytes",
    "edge_levels_materialized",
    "fixed_eps_bitset_bytes",
    "fixed_eps_triangular",
    "fixed_eps_bitset",
    "distance_autotune_direct_ms",
    "distance_autotune_tiled_ms",
    "distance_autotune_cublas_ms",
    "distance_autotune_sample_tiles",
    "distance_autotune_samples_per_candidate",
    "distance_autotune_cache_hit",
    "core_limit_bytes",
    "csr_count_and_sum_ms",
    "csr_scan_ms",
    "csr_adjacency_build_ms",
)

OUTPUT_COLUMNS = [
    "dataset",
    "D",
    "N",
    "repeticao",
    "implementation",
    "implementations_executed",
    "seed",
    "warmup_cuda",
    "distance_backend_requested",
    "distance_backend_resolved_multi_eps",
    "distance_backend_resolved_multi_minpts",
    "distance_backend_resolved_multi_both",
    "graph_backend_requested",
    "graph_backend_resolved_multi_eps",
    "graph_backend_resolved_multi_minpts",
    "graph_backend_resolved_multi_both",
    *[
        f"{field}_{mode}"
        for mode in BENCHMARK_MODES
        for field in CUML_BASED_WORKSPACE_FIELDS
    ],
    "cuml_available",
    "gpu_identity",
    "n_eps",
    "n_minpts",
    "n_config_grid",
    "n_chamadas_cuml_multi_eps",
    "n_chamadas_cuml_multi_minpts",
    "n_chamadas_cuml_multi_both",
    "eps_values",
    "minpts_values",
    "checkpoint_fingerprint",
    "configuration_fingerprint",
    "aggregation_fingerprint",
    "parameter_fingerprint",
    "tempo_multi_eps_ms",
    "tempo_multi_minpts_ms",
    "tempo_multi_both_ms",
    "tempo_experimental_multi_eps_ms",
    "tempo_experimental_multi_minpts_ms",
    "tempo_experimental_multi_both_ms",
    "tempo_cuml_based_multi_eps_ms",
    "tempo_cuml_based_multi_minpts_ms",
    "tempo_cuml_based_multi_both_ms",
    *[
        f"tempo_{implementation}_{mode}_{phase}_ms"
        for implementation in ("experimental", "cuml_based")
        for mode in BENCHMARK_MODES
        for phase in TIMING_PHASES
    ],
    "tempo_cuml_1_chamada_ms",
    "tempo_cuml_multi_eps_ms",
    "tempo_cuml_multi_minpts_ms",
    "tempo_cuml_multi_both_ms",
    # Legacy aliases are retained so older analysis scripts keep working.
    "tempo_cuml_multi_eps_3_chamadas_ms",
    "tempo_cuml_multi_minpts_4_chamadas_ms",
    "tempo_cuml_multi_both_12_chamadas_ms",
    "speedup_experimental_multi_eps_vs_cuml",
    "speedup_experimental_multi_minpts_vs_cuml",
    "speedup_experimental_multi_both_vs_cuml",
    "speedup_cuml_based_multi_eps_vs_cuml",
    "speedup_cuml_based_multi_minpts_vs_cuml",
    "speedup_cuml_based_multi_both_vs_cuml",
    "speedup_multi_eps_vs_cuml_3_eps",
    "speedup_multi_minpts_vs_cuml_4_minpts",
    "speedup_multi_both_vs_cuml_12_combinacoes",
    "erro",
]

OUTPUT_RENAME_MAP = {
    "multi_eps_ms": "tempo_multi_eps_ms",
    "multi_minpts_ms": "tempo_multi_minpts_ms",
    "multi_both_ms": "tempo_multi_both_ms",
    "cuml_fit_ms": "tempo_cuml_1_chamada_ms",
    "cuml_1_config_ref_ms": "tempo_cuml_1_chamada_ms",
    "cuml_multi_eps_ms": "tempo_cuml_multi_eps_ms",
    "cuml_multi_minpts_ms": "tempo_cuml_multi_minpts_ms",
    "cuml_multi_both_ms": "tempo_cuml_multi_both_ms",
    "speedup_cuml_vs_multi_eps": "speedup_experimental_multi_eps_vs_cuml",
    "speedup_cuml_vs_multi_minpts": "speedup_experimental_multi_minpts_vs_cuml",
    "speedup_cuml_vs_multi_both": "speedup_experimental_multi_both_vs_cuml",
}


def shard_suffix(shard_index: int, num_shards: int) -> str:
    return f"_shard{shard_index:02d}_of_{num_shards:02d}"


def validate_shard_args(shard_index: int, num_shards: int) -> None:
    if num_shards < 1:
        raise ValueError("--num-shards must be >= 1")
    if shard_index < 0 or shard_index >= num_shards:
        raise ValueError("--shard-index must be in [0, --num-shards)")


def select_shard(combinacoes: list[tuple[str, int, int]], shard_index: int, num_shards: int) -> list[tuple[str, int, int]]:
    validate_shard_args(shard_index, num_shards)
    if num_shards == 1:
        return combinacoes
    return [combo for idx, combo in enumerate(combinacoes) if idx % num_shards == shard_index]


def parse_csv_list(value: str, cast=str) -> list[Any]:
    items = [item.strip() for item in str(value).split(",") if item.strip()]
    return [cast(item) for item in items]


def selected_implementations(value: str) -> tuple[str, ...]:
    if value == "all":
        return ("experimental", "cuml_based")
    if value not in IMPLEMENTATION_CHOICES:
        raise ValueError(f"Unknown implementation: {value}")
    return (value,)


def retained_kernel_output_paths(
    data_dir: Path,
    dataset: str,
    n_samples: int,
    repetition: int,
    implementation: str,
    mode: str,
) -> tuple[Path, Path]:
    tag = f"{dataset}_{n_samples}_{repetition}_{implementation}_{mode}"
    return data_dir / f"labels_{tag}.bin", data_dir / f"core_{tag}.bin"


def retained_checkpoint_outputs_are_complete(
    data_dir: Path,
    dataset: str,
    n_samples: int,
    repetition: int,
    args: argparse.Namespace,
) -> bool:
    mode = str(getattr(args, "retain_kernel_output_mode", "none"))
    if mode == "none":
        return True
    if mode != "multi_minpts":
        raise ValueError(f"Unknown kernel output retention mode: {mode}")

    expected_items = int(args.n_minpts) * int(n_samples)
    expected_bytes = expected_items * np.dtype(np.int32).itemsize
    for implementation in selected_implementations(str(args.implementation)):
        labels_path, core_path = retained_kernel_output_paths(
            data_dir,
            dataset,
            n_samples,
            repetition,
            implementation,
            mode,
        )
        try:
            if (
                not labels_path.is_file()
                or not core_path.is_file()
                or labels_path.stat().st_size != expected_bytes
                or core_path.stat().st_size != expected_bytes
            ):
                return False
        except OSError:
            return False
    return True


def stable_fingerprint(payload: dict[str, Any]) -> str:
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _run_fingerprint_payload(
    args: argparse.Namespace,
    *,
    include_experimental_binary: bool,
    include_gpu_identity: bool,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema": CHECKPOINT_SCHEMA_VERSION,
        "seed": int(args.seed),
        "n_eps": int(args.n_eps),
        "n_minpts": int(args.n_minpts),
        "implementation": str(getattr(args, "implementation", "experimental")),
        "distance_backend": str(
            getattr(args, "distance_backend", "auto")
        ),
        "graph_backend": str(getattr(args, "graph_backend", "auto")),
        "warmup_cuda": bool(getattr(args, "warmup_cuda", True)),
        "skip_cuml": bool(getattr(args, "skip_cuml", False)),
        "cuml_available": getattr(args, "cuml_available", None),
        "cuml_version": getattr(args, "cuml_version", None),
        "cupy_version": getattr(args, "cupy_version", None),
        "profile_nvprof": bool(getattr(args, "profile_nvprof", False)),
        "validate_kernel_outputs": bool(
            getattr(args, "validate_kernel_outputs", False)
        ),
        "retain_kernel_output_mode": str(
            getattr(args, "retain_kernel_output_mode", "none")
        ),
        "cuda_arch": getattr(args, "cuda_arch", None),
        "runtime_options": {
            name: os.environ.get(name)
            for name in (
                "DBSCAN_BATCH_ROWS",
                "DBSCAN_CONFIG_BATCH_SIZE",
                "DBSCAN_MAX_GRAPH_MBYTES",
            )
        },
        "runner": getattr(args, "runner_identity", None),
        "nvcc": getattr(args, "nvcc_identity", None),
        "experimental_source": getattr(args, "experimental_source_identity", None),
        "experimental_aggregation": getattr(
            args, "experimental_aggregation_identity", None
        ),
        "cuml_based_binary": getattr(args, "cuml_based_binary_identity", None),
        "dataset_helper": getattr(args, "dataset_helper_identity", None),
    }
    if include_experimental_binary:
        payload["experimental_binary"] = getattr(
            args, "experimental_binary_identity", None
        )
    if include_gpu_identity:
        payload["gpu_identity"] = getattr(args, "gpu_identity", None)
    return payload


def checkpoint_fingerprint(args: argparse.Namespace) -> str:
    """Identify settings and exact executables that make a row resumable."""

    return stable_fingerprint(
        _run_fingerprint_payload(
            args,
            include_experimental_binary=True,
            include_gpu_identity=True,
        )
    )


def configuration_fingerprint(args: argparse.Namespace) -> str:
    """Identify one benchmark configuration independently of the GPU node."""

    return stable_fingerprint(
        _run_fingerprint_payload(
            args,
            include_experimental_binary=False,
            include_gpu_identity=False,
        )
    )


def aggregation_fingerprint(args: argparse.Namespace) -> str:
    """Identify a run across shards without build-path-only ELF differences."""

    return stable_fingerprint(
        _run_fingerprint_payload(
            args,
            include_experimental_binary=False,
            include_gpu_identity=True,
        )
    )


def expand_eps_values(values: Any, requested_count: int) -> list[float]:
    if requested_count < 1:
        raise ValueError("--n-eps must be >= 1")
    candidates = sorted(
        {
            float(np.float32(value))
            for value in list(values)
            if np.isfinite(float(value)) and float(value) >= 0.0
        }
    )
    if not candidates:
        raise ValueError("The DBSCAN parameter helper returned no eps value")
    candidates = candidates[:requested_count]

    if len(candidates) >= 2:
        step = np.float32(candidates[-1] - candidates[-2])
    else:
        step = np.float32(max(abs(candidates[-1]) * 0.25, 1.0e-6))
    if not np.isfinite(step) or step <= 0:
        step = np.float32(max(abs(candidates[-1]) * 0.25, 1.0e-6))

    float32_max = np.finfo(np.float32).max
    while len(candidates) < requested_count:
        proposed = np.float32(candidates[-1]) + step
        if not np.isfinite(proposed) or proposed > float32_max:
            raise ValueError(
                f"Cannot generate {requested_count} distinct finite float32 eps values"
            )
        if proposed <= np.float32(candidates[-1]):
            proposed = np.nextafter(
                np.float32(candidates[-1]), np.float32(np.inf), dtype=np.float32
            )
        if not np.isfinite(proposed):
            raise ValueError(
                f"Cannot generate {requested_count} distinct finite float32 eps values"
            )
        candidates.append(float(proposed))
    return candidates


def expand_minpts_values(values: Any, requested_count: int) -> list[int]:
    """Return a sorted runtime-sized minPts vector, including counts above four."""

    if requested_count < 1:
        raise ValueError("--n-minpts must be >= 1")
    candidates = sorted({int(value) for value in list(values) if int(value) >= 1})
    if not candidates:
        candidates = [4]
    candidates = candidates[:requested_count]

    if len(candidates) >= 2:
        step = max(1, candidates[-1] - candidates[-2])
    else:
        step = max(1, candidates[-1] // 2)
    int32_max = int(np.iinfo(np.int32).max)
    while len(candidates) < requested_count:
        next_value = candidates[-1] + step
        if next_value > int32_max:
            raise ValueError(
                f"Cannot generate {requested_count} distinct int32 minPts values"
            )
        candidates.append(next_value)
    return candidates


def parameter_fingerprint(
    seed: int,
    implementation: str,
    eps_values: list[float],
    minpts_values: list[int],
) -> str:
    return stable_fingerprint(
        {
            "seed": int(seed),
            "implementation": str(implementation),
            "eps_values_float32": [float(np.float32(value)) for value in eps_values],
            "minpts_values": [int(value) for value in minpts_values],
        }
    )


def checkpoint_parameter_fingerprint_matches(
    row: Any, args: argparse.Namespace
) -> bool:
    """Validate the effective parameter vectors stored in a checkpoint row."""

    try:
        eps_raw = row.get("eps_values")
        minpts_raw = row.get("minpts_values")
        eps_values = json.loads(eps_raw) if isinstance(eps_raw, str) else list(eps_raw)
        minpts_values = (
            json.loads(minpts_raw)
            if isinstance(minpts_raw, str)
            else list(minpts_raw)
        )
        eps_values = [float(value) for value in eps_values]
        minpts_values = [int(value) for value in minpts_values]
        if not all(np.isfinite(value) and value > 0 for value in eps_values):
            return False
        if not all(value >= 1 for value in minpts_values):
            return False
        if len(eps_values) != int(args.n_eps) or len(minpts_values) != int(
            args.n_minpts
        ):
            return False
        if int(row.get("n_eps")) != len(eps_values) or int(
            row.get("n_minpts")
        ) != len(minpts_values):
            return False
    except (TypeError, ValueError, json.JSONDecodeError):
        return False

    expected = parameter_fingerprint(
        args.seed,
        getattr(args, "implementation", "experimental"),
        eps_values,
        minpts_values,
    )
    return str(row.get("parameter_fingerprint", "")) == expected


def resolve_binary_path(path: Path, project_dir: Path, script_dir: Path) -> Path:
    """Resolve CLI binary paths while supporting invocation from repo or script dir."""

    if path.is_absolute():
        candidates = [path]
    else:
        candidates = [project_dir / path, script_dir / path]
    if os.name == "nt":
        candidates += [
            candidate.with_suffix(".exe")
            for candidate in list(candidates)
            if candidate.suffix.lower() != ".exe"
        ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return candidates[0].resolve()


def file_identity(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def experimental_compile_flags(cuda_arch: str) -> list[str]:
    return [
        "-O3",
        "-std=c++17",
        f"arch=compute_{cuda_arch},code=sm_{cuda_arch}",
        f"arch=compute_{cuda_arch},code=compute_{cuda_arch}",
    ]


def trusted_experimental_build_metadata(
    metadata_path: Path,
    binary_path: Path,
    source_identity: str,
    *,
    requested_arch: str | None,
    required_nvcc_identity: str | None,
) -> dict[str, Any] | None:
    """Return metadata only when it proves that a reusable ELF is compatible."""

    if not metadata_path.is_file() or not binary_path.is_file():
        return None
    if os.name != "nt" and not os.access(binary_path, os.X_OK):
        return None
    try:
        candidate = json.loads(metadata_path.read_text(encoding="utf-8"))
        recorded_arch = str(candidate.get("cuda_arch", ""))
        if not recorded_arch.isdigit():
            return None
        if requested_arch is not None and recorded_arch != requested_arch:
            return None
        recorded_nvcc = candidate.get("nvcc_identity")
        if (
            required_nvcc_identity is not None
            and recorded_nvcc != required_nvcc_identity
        ):
            return None
        compile_flags = experimental_compile_flags(recorded_arch)
        binary_identity = file_identity(binary_path)
        semantic_identity = stable_fingerprint(
            {
                "source": source_identity,
                "cuda_arch": recorded_arch,
                "compile_flags": compile_flags,
                "nvcc": recorded_nvcc,
            }
        )
        if (
            candidate.get("schema") != 1
            or candidate.get("binary_identity") != binary_identity
            or candidate.get("source_identity") != source_identity
            or candidate.get("compile_flags") != compile_flags
            or candidate.get("aggregation_identity") != semantic_identity
        ):
            return None
        return candidate
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None


def numeric_timing(result: dict[str, Any], *keys: str) -> float:
    for key in keys:
        if key in result:
            try:
                return float(result[key])
            except (TypeError, ValueError):
                continue
    return np.nan


PHASE_OUTPUT_KEYS = {
    "neighborhood": ("neighborhood_ms", "event_degree_ms", "event_count_ms"),
    "core_marking": ("core_marking_ms", "event_mark_ms"),
    "graph_or_union": (
        "graph_or_union_ms",
        "event_connect_graph_ms",
        "event_connect_ms",
    ),
    "border_assignment": (
        "border_assignment_ms",
        "event_assign_graph_ms",
        "event_assign_ms",
    ),
}


def phase_timing(
    output: dict[str, Any], implementation: str, phase: str
) -> float:
    explicit_key = PHASE_OUTPUT_KEYS[phase][0]
    explicit = numeric_timing(output, explicit_key)
    if np.isfinite(explicit):
        return explicit

    if implementation == "experimental" and phase == "neighborhood":
        component_keys = ("event_degree_ms", "event_prefix_ms", "event_adj_ms")
    elif implementation == "experimental" and phase == "graph_or_union":
        component_keys = ("event_connect_graph_ms", "event_flatten_ms")
    else:
        component_keys = PHASE_OUTPUT_KEYS[phase][1:]

    components = [
        numeric_timing(output, key)
        for key in component_keys
        if key in output
    ]
    components = [value for value in components if np.isfinite(value)]
    return float(sum(components)) if components else np.nan


def safe_speedup(baseline_ms: float, candidate_ms: float) -> float:
    if not np.isfinite(baseline_ms) or not np.isfinite(candidate_ms) or candidate_ms <= 0:
        return np.nan
    return float(baseline_ms / candidate_ms)


def load_notebook(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def cell_sources(notebook: dict[str, Any]) -> list[str]:
    sources = []
    for cell in notebook.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        source = cell.get("source", "")
        if isinstance(source, list):
            source = "".join(source)
        sources.append(source)
    return sources


def extract_cuda_source(notebook: dict[str, Any]) -> str:
    for source in cell_sources(notebook):
        if source.lstrip().startswith("%%writefile") and "dbscan_multi_baixo_nivel.cu" in source.splitlines()[0]:
            return "\n".join(source.splitlines()[1:]) + "\n"
    raise RuntimeError("Could not find the %%writefile cell for dbscan_multi_baixo_nivel.cu")


def extract_dataset_helpers(notebook: dict[str, Any]) -> str:
    for source in cell_sources(notebook):
        if "def make_synthetic_dataset" in source and "def sugerir_parametros_dbscan" in source:
            return source
    raise RuntimeError("Could not find dataset/parameter helper functions in the notebook")


def write_cuda_source(notebook: dict[str, Any], cuda_src: Path) -> None:
    cuda_src.write_text(extract_cuda_source(notebook), encoding="utf-8")


def copy_cuda_source(cuda_source_file: Path, cuda_src: Path) -> None:
    cuda_src.write_text(cuda_source_file.read_text(encoding="utf-8"), encoding="utf-8")


def compile_cuda(cuda_src: Path, cuda_bin: Path, arch: str) -> None:
    cmd = [
        "nvcc",
        "-O3",
        "-std=c++17",
        "-gencode",
        f"arch=compute_{arch},code=sm_{arch}",
        "-gencode",
        f"arch=compute_{arch},code=compute_{arch}",
        str(cuda_src),
        "-o",
        str(cuda_bin),
    ]
    print("Compiling CUDA:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def parse_stdout_cuda(stdout_text: str) -> dict[str, Any]:
    resultado: dict[str, Any] = {}
    for parte in stdout_text.strip().split():
        if "=" not in parte:
            continue
        chave, valor = parte.split("=", 1)
        try:
            resultado[chave] = float(valor) if "." in valor else int(valor)
        except ValueError:
            resultado[chave] = valor
    return resultado


def safe_filename(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")


def save_nvprof_output(
    nvprof_dir: Path | None,
    mode: str,
    tag: str,
    argv: list[str],
    resultado: subprocess.CompletedProcess[str],
) -> None:
    if nvprof_dir is None:
        return
    nvprof_dir.mkdir(parents=True, exist_ok=True)
    output_path = nvprof_dir / f"{safe_filename(tag)}_{safe_filename(mode)}.txt"
    output_path.write_text(
        "\n".join(
            [
                "command:",
                " ".join(argv),
                "",
                f"returncode: {resultado.returncode}",
                "",
                "stdout:",
                resultado.stdout or "",
                "",
                "stderr:",
                resultado.stderr or "",
            ]
        ),
        encoding="utf-8",
    )


def load_cuml(
    skip_cuml: bool, require_cuml: bool | None = None
) -> tuple[bool, Any, Any]:
    if require_cuml is None:
        require_cuml = not skip_cuml
    if skip_cuml:
        if require_cuml:
            raise RuntimeError("--require-cuml cannot be combined with --skip-cuml")
        return False, None, None
    try:
        import cupy
        from cuml.cluster import DBSCAN as cuDBSCAN

        print("cuML available.", flush=True)
        print("CuPy:", getattr(cupy, "__version__", "unknown"), flush=True)
        return True, cuDBSCAN, cupy
    except Exception as exc:
        if require_cuml:
            raise RuntimeError(f"cuML is required but could not be imported: {exc}") from exc
        print("cuML unavailable; continuing without cuML comparison.", flush=True)
        print(f"Import error: {exc}", flush=True)
        return False, None, None


def detect_gpu_identity(cupy_module: Any | None) -> dict[str, Any]:
    """Return model/runtime identity without tying aggregation to a GPU UUID."""

    if cupy_module is None:
        try:
            import cupy as cupy_module
        except Exception:
            cupy_module = None

    exact_driver_version = "unavailable"
    try:
        driver_query = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=driver_version",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        exact_driver_version = next(
            line.strip()
            for line in driver_query.stdout.splitlines()
            if line.strip()
        )
    except Exception as exc:
        print(f"nvidia-smi driver query failed: {exc}", flush=True)

    if cupy_module is not None:
        try:
            device = cupy_module.cuda.Device()
            properties = cupy_module.cuda.runtime.getDeviceProperties(device.id)
            name = properties.get("name", "unknown")
            if isinstance(name, bytes):
                name = name.decode(errors="replace")
            major = int(properties.get("major", -1))
            minor = int(properties.get("minor", -1))
            return {
                "model": str(name),
                "compute_capability": (
                    f"{major}.{minor}" if major >= 0 and minor >= 0 else "unknown"
                ),
                "driver_version": exact_driver_version,
                "cuda_driver_api_version": int(
                    cupy_module.cuda.runtime.driverGetVersion()
                ),
                "cuda_runtime_version": int(
                    cupy_module.cuda.runtime.runtimeGetVersion()
                ),
            }
        except Exception as exc:
            print(f"CuPy GPU identity query failed: {exc}", flush=True)

    # CUDA_VISIBLE_DEVICES can be a logical ordinal remapped by Slurm and must
    # not be passed directly to NVML/nvidia-smi. Prefer Slurm's physical GPU
    # identifier or an explicit UUID. Without either, accept an unqualified
    # query only when nvidia-smi exposes exactly one GPU.
    physical_visible = (
        os.environ.get("SLURM_STEP_GPUS")
        or os.environ.get("SLURM_JOB_GPUS")
        or os.environ.get("NVIDIA_VISIBLE_DEVICES")
        or ""
    ).split(",", 1)[0].strip()
    cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",", 1)[
        0
    ].strip()
    target = physical_visible
    if not target and cuda_visible.startswith(("GPU-", "MIG-")):
        target = cuda_visible

    command = [
        "nvidia-smi",
        "--query-gpu=name,compute_cap,driver_version",
        "--format=csv,noheader",
    ]
    if target and target not in {"-1", "NoDevFiles", "all", "void"}:
        command[1:1] = ["-i", target]
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True, timeout=15, check=True
        )
        lines = [
            line.strip() for line in completed.stdout.splitlines() if line.strip()
        ]
        if len(lines) != 1:
            raise RuntimeError(
                "nvidia-smi exposed multiple GPUs but no unambiguous physical "
                "Slurm/UUID identifier was available"
            )
        first_line = lines[0]
        model, capability, driver = [part.strip() for part in first_line.split(",", 2)]
        return {
            "model": model,
            "compute_capability": capability,
            "driver_version": driver,
            "cuda_runtime_version": "unavailable_without_cupy",
        }
    except Exception as exc:
        print(f"nvidia-smi GPU identity query failed: {exc}", flush=True)
        return {"status": "unavailable", "error_type": type(exc).__name__}


def run_kernel_cuda(
    mode: str,
    x_matrix: np.ndarray,
    extra_args: list[Any],
    tag: str,
    data_dir: Path,
    cuda_bin: Path,
    timeout_s: int,
    profile_nvprof: bool,
    print_nvprof: bool,
    warmup_cuda: bool,
    nvprof_dir: Path | None,
    implementation: str = "experimental",
    validate_outputs: bool = False,
    distance_backend: str = "auto",
    graph_backend: str = "auto",
    retain_outputs: bool = False,
) -> dict[str, Any]:
    n, d = x_matrix.shape
    input_path = data_dir / f"X_{tag}.bin"
    labels_path = data_dir / f"labels_{tag}.bin"
    core_path = data_dir / f"core_{tag}.bin"

    np.ascontiguousarray(x_matrix, dtype=np.float32).tofile(input_path)

    base_argv = [
        str(cuda_bin),
        mode,
        str(input_path),
        str(labels_path),
        str(core_path),
        str(n),
        str(d),
    ]
    base_argv += [str(a) for a in extra_args]
    if implementation == "cuml_based":
        # Compacting root IDs is optional and currently host-side. Benchmarks
        # disable it so every implementation's reported total remains GPU work.
        base_argv += [
            "--final-relabel",
            "0",
            "--distance-backend",
            distance_backend,
            "--graph-backend",
            graph_backend,
        ]

    if profile_nvprof:
        argv = ["nvprof", "--profile-from-start", "off"] + base_argv
    else:
        argv = base_argv

    env = os.environ.copy()
    env["DBSCAN_CUDA_WARMUP"] = "1" if warmup_cuda else "0"
    completed_successfully = False
    try:
        resultado = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s, env=env)
        if profile_nvprof:
            save_nvprof_output(nvprof_dir, mode, tag, argv, resultado)

        if profile_nvprof and print_nvprof and resultado.stderr:
            print(resultado.stderr, flush=True)

        if resultado.returncode != 0:
            detalhe = resultado.stderr.strip() or resultado.stdout.strip()
            raise RuntimeError(
                f"Kernel CUDA failed (implementation={implementation}, mode={mode}, tag={tag}): {detalhe}"
            )

        parsed = parse_stdout_cuda(resultado.stdout)
        if "event_total_ms" not in parsed:
            raise RuntimeError(f"Could not parse event_total_ms from CUDA output: {resultado.stdout}")
        reported_implementation = parsed.get("implementation")
        if (
            reported_implementation is not None
            and implementation == "cuml_based"
            and reported_implementation != implementation
        ):
            raise RuntimeError(
                "Unexpected implementation reported by CUDA binary: "
                f"expected={implementation} got={reported_implementation}"
            )
        if validate_outputs:
            try:
                groups = int(parsed.get("groups", 1))
            except (TypeError, ValueError) as exc:
                raise RuntimeError(f"Invalid groups metadata in CUDA output: {parsed.get('groups')}") from exc
            expected_items = groups * n
            labels = np.fromfile(labels_path, dtype=np.int32)
            core = np.fromfile(core_path, dtype=np.int32)
            if labels.size != expected_items or core.size != expected_items:
                raise RuntimeError(
                    "CUDA output size mismatch "
                    f"(implementation={implementation}, mode={mode}): "
                    f"expected {expected_items} int32 values, "
                    f"got labels={labels.size}, core={core.size}"
                )
            if not set(np.unique(core)).issubset({0, 1}):
                raise RuntimeError(
                    f"CUDA core output is not a binary mask (implementation={implementation}, mode={mode})"
                )
            # Arrays are intentionally optional because a full benchmark grid can
            # otherwise retain a large amount of host memory.
            parsed["labels"] = labels
            parsed["core"] = core
        completed_successfully = True
        return parsed
    finally:
        cleanup_paths = [input_path]
        if not (retain_outputs and completed_successfully):
            cleanup_paths.extend((labels_path, core_path))
        for temp_path in cleanup_paths:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError as exc:
                print(f"Warning: could not remove temp file {temp_path}: {exc}", flush=True)


def run_cuml(cu_dbscan: Any, cupy_module: Any, x_matrix_gpu: Any, eps: float, min_samples: int) -> float:
    model_warmup = cu_dbscan(eps=float(eps), min_samples=int(min_samples))
    model_warmup.fit(x_matrix_gpu)
    cupy_module.cuda.runtime.deviceSynchronize()
    del model_warmup

    model = cu_dbscan(eps=float(eps), min_samples=int(min_samples))
    start_event = cupy_module.cuda.Event()
    end_event = cupy_module.cuda.Event()
    start_event.record()
    model.fit(x_matrix_gpu)
    end_event.record()
    end_event.synchronize()
    return float(cupy_module.cuda.get_elapsed_time(start_event, end_event))


def install_notebook_helpers(notebook: dict[str, Any], namespace: dict[str, Any]) -> None:
    source = extract_dataset_helpers(notebook)
    exec(compile(source, "<notebook_dataset_helpers>", "exec"), namespace)


def install_dataset_helpers(script_dir: Path, notebook: dict[str, Any] | None, namespace: dict[str, Any]) -> None:
    helper_file = script_dir / "datasets_sinteticos.py"
    if helper_file.exists():
        spec = importlib.util.spec_from_file_location("datasets_sinteticos", helper_file)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Could not load dataset helper module: {helper_file}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        namespace["make_synthetic_dataset"] = module.make_synthetic_dataset
        namespace["load_dataset_from_config"] = module.load_dataset_from_config
        namespace["sugerir_parametros_dbscan"] = module.sugerir_parametros_dbscan
        print("dataset_helpers:", helper_file, flush=True)
        return

    if notebook is None:
        raise RuntimeError("Could not find datasets_sinteticos.py and no notebook was provided for fallback")

    print("dataset_helpers: extracted from notebook helper cell", flush=True)
    install_notebook_helpers(notebook, namespace)


def validate_mode_metadata(
    output: dict[str, Any],
    implementation: str,
    mode: str,
    n_eps: int,
    n_minpts: int,
    warmup_cuda: bool,
    distance_backend: str = "auto",
    graph_backend: str = "auto",
) -> None:
    expected_n_eps = n_eps if mode in ("multi_eps", "multi_both") else 1
    expected_n_minpts = n_minpts if mode in ("multi_minpts", "multi_both") else 1
    expected_groups = expected_n_eps * expected_n_minpts

    expected_values = {
        "mode": mode,
        "groups": expected_groups,
        "cuda_warmup": int(bool(warmup_cuda)),
    }
    if implementation == "cuml_based":
        expected_values.update(
            {
                "implementation": "cuml_based",
                "generic_parameter_path": 1,
                "n_eps": expected_n_eps,
                "n_minpts": expected_n_minpts,
                "final_relabel": 0,
                "distance_backend_requested": distance_backend,
                "graph_backend_requested": graph_backend,
            }
        )

    for key, expected in expected_values.items():
        if key not in output:
            raise RuntimeError(
                f"{implementation} binary omitted required metadata {key} in mode={mode}"
            )
        actual = output[key]
        if isinstance(expected, int):
            try:
                actual = int(actual)
            except (TypeError, ValueError) as exc:
                raise RuntimeError(
                    f"Invalid {key} metadata from {implementation} mode={mode}: {actual}"
                ) from exc
        if actual != expected:
            raise RuntimeError(
                f"Unexpected {key} metadata from {implementation} mode={mode}: "
                f"expected={expected} got={actual}"
            )

    if implementation == "cuml_based":
        resolved = output.get("distance_backend_resolved")
        if resolved not in ("direct", "tiled", "cublas"):
            raise RuntimeError(
                "Invalid distance_backend_resolved metadata from "
                f"{implementation} mode={mode}: {resolved}"
            )
        if distance_backend != "auto" and resolved != distance_backend:
            raise RuntimeError(
                "Explicit distance backend was not honored by "
                f"{implementation} mode={mode}: "
                f"requested={distance_backend} resolved={resolved}"
            )
        resolved_graph = output.get("graph_backend_resolved")
        if resolved_graph not in ("csr", "packed", "streaming"):
            raise RuntimeError(
                "Invalid graph_backend_resolved metadata from "
                f"{implementation} mode={mode}: {resolved_graph}"
            )
        if graph_backend != "auto" and resolved_graph != graph_backend:
            raise RuntimeError(
                "Explicit graph backend was not honored by "
                f"{implementation} mode={mode}: "
                f"requested={graph_backend} resolved={resolved_graph}"
            )

    total_ms = numeric_timing(output, "event_total_ms", "total_ms")
    if not np.isfinite(total_ms) or total_ms < 0:
        raise RuntimeError(
            f"Missing/invalid total timing from {implementation} mode={mode}: {total_ms}"
        )
    for phase in TIMING_PHASES:
        value = phase_timing(output, implementation, phase)
        if not np.isfinite(value) or value < 0:
            raise RuntimeError(
                f"Missing/invalid {phase} timing from {implementation} mode={mode}: {value}"
            )


def run_implementation_modes(
    implementation: str,
    cuda_bin: Path,
    x_matrix: np.ndarray,
    eps_values: list[float],
    minpts_values: list[int],
    eps_ref: float,
    min_pts_ref: int,
    tag: str,
    data_dir: Path,
    args: argparse.Namespace,
) -> dict[str, dict[str, Any]]:
    mode_args = {
        "multi_eps": [int(min_pts_ref), len(eps_values), *eps_values],
        "multi_minpts": [float(eps_ref), len(minpts_values), *minpts_values],
        "multi_both": [
            len(eps_values),
            len(minpts_values),
            *eps_values,
            *minpts_values,
        ],
    }
    outputs: dict[str, dict[str, Any]] = {}
    for mode in BENCHMARK_MODES:
        retain_outputs = (
            getattr(args, "retain_kernel_output_mode", "none") == mode
        )
        output_tag = f"{tag}_{implementation}_{mode}"
        output = run_kernel_cuda(
            mode,
            x_matrix,
            mode_args[mode],
            output_tag,
            data_dir,
            cuda_bin,
            args.timeout_kernel_s,
            args.profile_nvprof,
            args.print_nvprof,
            args.warmup_cuda,
            args.nvprof_dir if args.profile_nvprof else None,
            implementation=implementation,
            validate_outputs=getattr(args, "validate_kernel_outputs", False),
            distance_backend=getattr(args, "distance_backend", "auto"),
            graph_backend=getattr(args, "graph_backend", "auto"),
            retain_outputs=retain_outputs,
        )
        try:
            validate_mode_metadata(
                output,
                implementation,
                mode,
                len(eps_values),
                len(minpts_values),
                args.warmup_cuda,
                getattr(args, "distance_backend", "auto"),
                getattr(args, "graph_backend", "auto"),
            )
        except Exception:
            if retain_outputs:
                for retained_path in (
                    data_dir / f"labels_{output_tag}.bin",
                    data_dir / f"core_{output_tag}.bin",
                ):
                    try:
                        retained_path.unlink(missing_ok=True)
                    except OSError as exc:
                        print(
                            f"Warning: failed to remove invalid retained file "
                            f"{retained_path}: {exc}",
                            file=sys.stderr,
                            flush=True,
                        )
            raise
        outputs[mode] = output
    return outputs


def execute_experiment(
    dataset_name: str,
    n_samples: int,
    repeticao: int,
    namespace: dict[str, Any],
    args: argparse.Namespace,
    data_dir: Path,
    cuda_bin: Path | None,
    cuml_available: bool,
    cu_dbscan: Any,
    cupy_module: Any,
    cuml_based_bin: Path | None = None,
) -> dict[str, Any]:
    load_dataset_from_config = namespace["load_dataset_from_config"]
    sugerir_parametros_dbscan = namespace["sugerir_parametros_dbscan"]

    config = {"dataset_name": dataset_name, "n_samples": int(n_samples)}
    loaded = load_dataset_from_config(config, seed=args.seed, verbose=False)
    x_matrix = loaded["X"]
    d_dim = int(loaded["D"])

    eps_values, minpts_values, min_pts_ref, dim_int = sugerir_parametros_dbscan(
        x_matrix, seed=args.seed, mostrar=False
    )
    eps_values = expand_eps_values(eps_values, args.n_eps)

    eps_ref_idx = len(eps_values) // 2
    eps_ref = float(eps_values[eps_ref_idx])

    minpts_values = expand_minpts_values(minpts_values, args.n_minpts)
    try:
        minpts_ref_idx = minpts_values.index(int(min_pts_ref))
    except ValueError:
        minpts_ref_idx = len(minpts_values) // 2
        min_pts_ref = int(minpts_values[minpts_ref_idx])

    tag = f"{dataset_name}_{n_samples}_{repeticao}"
    requested_implementation = getattr(args, "implementation", "experimental")
    implementations = selected_implementations(requested_implementation)
    binaries = {
        "experimental": cuda_bin,
        "cuml_based": cuml_based_bin,
    }
    implementation_outputs: dict[str, dict[str, dict[str, Any]]] = {}
    for implementation in implementations:
        binary = binaries[implementation]
        if binary is None:
            raise RuntimeError(f"No binary configured for implementation={implementation}")
        implementation_outputs[implementation] = run_implementation_modes(
            implementation,
            binary,
            x_matrix,
            eps_values,
            minpts_values,
            eps_ref,
            int(min_pts_ref),
            tag,
            data_dir,
            args,
        )

    cuml_1_config_ref_ms = np.nan
    cuml_multi_eps_ms = np.nan
    cuml_multi_minpts_ms = np.nan
    cuml_multi_both_ms = np.nan

    if cuml_available:
        x_matrix_gpu = cupy_module.asarray(np.ascontiguousarray(x_matrix, dtype=np.float32))
        cupy_module.cuda.runtime.deviceSynchronize()
        cuml_grid_tempos = []
        for eps in eps_values:
            linha_tempos = []
            for minpts in minpts_values:
                linha_tempos.append(run_cuml(cu_dbscan, cupy_module, x_matrix_gpu, float(eps), int(minpts)))
            cuml_grid_tempos.append(linha_tempos)

        cuml_1_config_ref_ms = cuml_grid_tempos[eps_ref_idx][minpts_ref_idx]
        cuml_multi_eps_ms = sum(linha[minpts_ref_idx] for linha in cuml_grid_tempos)
        cuml_multi_minpts_ms = sum(cuml_grid_tempos[eps_ref_idx])
        cuml_multi_both_ms = sum(sum(linha) for linha in cuml_grid_tempos)
        del x_matrix_gpu

    row: dict[str, Any] = {
        "dataset": dataset_name,
        "D": d_dim,
        "N": int(n_samples),
        "repeticao": int(repeticao),
        "implementation": requested_implementation,
        "implementations_executed": ",".join(implementations),
        "seed": int(args.seed),
        "warmup_cuda": bool(args.warmup_cuda),
        "distance_backend_requested": getattr(args, "distance_backend", "auto"),
        **{
            f"distance_backend_resolved_{mode}": (
                implementation_outputs["cuml_based"][mode][
                    "distance_backend_resolved"
                ]
                if "cuml_based" in implementation_outputs
                else np.nan
            )
            for mode in BENCHMARK_MODES
        },
        "graph_backend_requested": getattr(args, "graph_backend", "auto"),
        **{
            f"graph_backend_resolved_{mode}": (
                implementation_outputs["cuml_based"][mode][
                    "graph_backend_resolved"
                ]
                if "cuml_based" in implementation_outputs
                else np.nan
            )
            for mode in BENCHMARK_MODES
        },
        **{
            f"{field}_{mode}": (
                implementation_outputs["cuml_based"][mode].get(field, np.nan)
                if "cuml_based" in implementation_outputs
                else np.nan
            )
            for mode in BENCHMARK_MODES
            for field in CUML_BASED_WORKSPACE_FIELDS
        },
        "cuml_available": bool(cuml_available),
        "gpu_identity": json.dumps(
            args.gpu_identity, sort_keys=True, separators=(",", ":")
        ),
        "n_eps": len(eps_values),
        "n_minpts": len(minpts_values),
        "n_config_grid": len(eps_values) * len(minpts_values),
        "n_chamadas_cuml_multi_eps": len(eps_values),
        "n_chamadas_cuml_multi_minpts": len(minpts_values),
        "n_chamadas_cuml_multi_both": len(eps_values) * len(minpts_values),
        "eps_values": json.dumps(eps_values, separators=(",", ":")),
        "minpts_values": json.dumps(minpts_values, separators=(",", ":")),
        "checkpoint_fingerprint": checkpoint_fingerprint(args),
        "configuration_fingerprint": configuration_fingerprint(args),
        "aggregation_fingerprint": aggregation_fingerprint(args),
        "parameter_fingerprint": parameter_fingerprint(
            args.seed,
            requested_implementation,
            eps_values,
            minpts_values,
        ),
        "tempo_cuml_1_chamada_ms": cuml_1_config_ref_ms,
        "tempo_cuml_multi_eps_ms": cuml_multi_eps_ms,
        "tempo_cuml_multi_minpts_ms": cuml_multi_minpts_ms,
        "tempo_cuml_multi_both_ms": cuml_multi_both_ms,
        # Fixed-count compatibility aliases are populated only when truthful.
        "tempo_cuml_multi_eps_3_chamadas_ms": (
            cuml_multi_eps_ms if len(eps_values) == 3 else np.nan
        ),
        "tempo_cuml_multi_minpts_4_chamadas_ms": (
            cuml_multi_minpts_ms if len(minpts_values) == 4 else np.nan
        ),
        "tempo_cuml_multi_both_12_chamadas_ms": (
            cuml_multi_both_ms
            if len(eps_values) * len(minpts_values) == 12
            else np.nan
        ),
        "erro": np.nan,
    }

    cuml_totals = {
        "multi_eps": float(cuml_multi_eps_ms),
        "multi_minpts": float(cuml_multi_minpts_ms),
        "multi_both": float(cuml_multi_both_ms),
    }
    for implementation, mode_outputs in implementation_outputs.items():
        for mode, output in mode_outputs.items():
            total_ms = numeric_timing(output, "event_total_ms", "total_ms")
            row[f"tempo_{implementation}_{mode}_ms"] = total_ms
            for phase in TIMING_PHASES:
                row[f"tempo_{implementation}_{mode}_{phase}_ms"] = phase_timing(
                    output, implementation, phase
                )
            row[f"speedup_{implementation}_{mode}_vs_cuml"] = safe_speedup(
                cuml_totals[mode], total_ms
            )

    legacy_implementation = (
        "experimental"
        if "experimental" in implementation_outputs
        else next(iter(implementation_outputs))
    )
    for mode in BENCHMARK_MODES:
        row[f"tempo_{mode}_ms"] = row[
            f"tempo_{legacy_implementation}_{mode}_ms"
        ]
    row["speedup_multi_eps_vs_cuml_3_eps"] = (
        row[f"speedup_{legacy_implementation}_multi_eps_vs_cuml"]
        if len(eps_values) == 3
        else np.nan
    )
    row["speedup_multi_minpts_vs_cuml_4_minpts"] = (
        row[f"speedup_{legacy_implementation}_multi_minpts_vs_cuml"]
        if len(minpts_values) == 4
        else np.nan
    )
    row["speedup_multi_both_vs_cuml_12_combinacoes"] = (
        row[f"speedup_{legacy_implementation}_multi_both_vs_cuml"]
        if len(eps_values) * len(minpts_values) == 12
        else np.nan
    )

    return row


def simplify_results_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    def coalesce(target_col: str, source_col: str) -> None:
        if source_col not in df.columns:
            return
        if target_col not in df.columns:
            df[target_col] = df[source_col]
        else:
            df[target_col] = df[target_col].where(df[target_col].notna(), df[source_col])

    def coalesce_where(
        target_col: str, source_col: str, eligible: pd.Series
    ) -> None:
        if source_col not in df.columns:
            return
        if target_col not in df.columns:
            df[target_col] = np.nan
        missing = df[target_col].isna() & eligible
        df.loc[missing, target_col] = df.loc[missing, source_col]

    for source_col, target_col in OUTPUT_RENAME_MAP.items():
        coalesce(target_col, source_col)
    if "implementation" not in df.columns:
        df["implementation"] = "experimental"
    else:
        df["implementation"] = df["implementation"].fillna("experimental")
    if "implementations_executed" not in df.columns:
        df["implementations_executed"] = df["implementation"]
    else:
        df["implementations_executed"] = df["implementations_executed"].fillna(
            df["implementation"]
        )

    legacy_is_experimental = df["implementation"] != "cuml_based"
    n_eps_numeric = (
        pd.to_numeric(df["n_eps"], errors="coerce")
        if "n_eps" in df.columns
        else pd.Series(np.nan, index=df.index)
    )
    n_minpts_numeric = (
        pd.to_numeric(df["n_minpts"], errors="coerce")
        if "n_minpts" in df.columns
        else pd.Series(np.nan, index=df.index)
    )
    legacy_alias_eligible = {
        "multi_eps": n_eps_numeric.isna() | (n_eps_numeric == 3),
        "multi_minpts": n_minpts_numeric.isna() | (n_minpts_numeric == 4),
        "multi_both": (
            n_eps_numeric.isna()
            | n_minpts_numeric.isna()
            | (n_eps_numeric * n_minpts_numeric == 12)
        ),
    }
    for mode in BENCHMARK_MODES:
        coalesce_where(
            f"tempo_experimental_{mode}_ms",
            f"tempo_{mode}_ms",
            legacy_is_experimental,
        )
        coalesce(f"tempo_{mode}_ms", f"tempo_experimental_{mode}_ms")
        coalesce(f"tempo_{mode}_ms", f"tempo_cuml_based_{mode}_ms")

        generic_cuml = f"tempo_cuml_{mode}_ms"
        legacy_cuml = {
            "multi_eps": "tempo_cuml_multi_eps_3_chamadas_ms",
            "multi_minpts": "tempo_cuml_multi_minpts_4_chamadas_ms",
            "multi_both": "tempo_cuml_multi_both_12_chamadas_ms",
        }[mode]
        coalesce(generic_cuml, legacy_cuml)
        coalesce_where(
            legacy_cuml,
            generic_cuml,
            legacy_alias_eligible[mode],
        )

        generic_speedup = f"speedup_experimental_{mode}_vs_cuml"
        legacy_speedup = {
            "multi_eps": "speedup_multi_eps_vs_cuml_3_eps",
            "multi_minpts": "speedup_multi_minpts_vs_cuml_4_minpts",
            "multi_both": "speedup_multi_both_vs_cuml_12_combinacoes",
        }[mode]
        coalesce_where(generic_speedup, legacy_speedup, legacy_is_experimental)
        coalesce_where(
            legacy_speedup,
            generic_speedup,
            legacy_alias_eligible[mode],
        )
        coalesce_where(
            legacy_speedup,
            f"speedup_cuml_based_{mode}_vs_cuml",
            legacy_alias_eligible[mode],
        )
    if "n_eps" in df.columns:
        coalesce("n_chamadas_cuml_multi_eps", "n_eps")
    if "n_minpts" in df.columns:
        coalesce("n_chamadas_cuml_multi_minpts", "n_minpts")
    if "n_config_grid" in df.columns:
        coalesce("n_chamadas_cuml_multi_both", "n_config_grid")
    coalesce("aggregation_fingerprint", "checkpoint_fingerprint")
    coalesce("configuration_fingerprint", "aggregation_fingerprint")
    missing_columns = [col for col in OUTPUT_COLUMNS if col not in df.columns]
    if missing_columns:
        df = pd.concat(
            [
                df,
                pd.DataFrame(np.nan, index=df.index, columns=missing_columns),
            ],
            axis=1,
        )
    return df[OUTPUT_COLUMNS]


def save_checkpoint(resultados: list[dict[str, Any]], checkpoint_csv: Path) -> pd.DataFrame:
    df = simplify_results_df(pd.DataFrame(resultados))
    tmp_path = checkpoint_csv.with_suffix(checkpoint_csv.suffix + ".tmp")
    df.to_csv(tmp_path, index=False)
    tmp_path.replace(checkpoint_csv)
    return df


def aggregate_results(df_resultados: pd.DataFrame, output_csv: Path) -> pd.DataFrame:
    df_resultados = simplify_results_df(df_resultados)
    if "erro" in df_resultados.columns:
        df_validos = df_resultados[df_resultados["erro"].isna()].copy()
    else:
        df_validos = df_resultados.copy()

    metricas = [
        column
        for column in OUTPUT_COLUMNS
        if column.startswith("tempo_") or column.startswith("speedup_")
    ]
    metricas = [m for m in metricas if m in df_validos.columns]
    group_cols = [
        "dataset",
        "D",
        "N",
        "implementation",
        "distance_backend_requested",
        "distance_backend_resolved_multi_eps",
        "distance_backend_resolved_multi_minpts",
        "distance_backend_resolved_multi_both",
        "graph_backend_requested",
        "graph_backend_resolved_multi_eps",
        "graph_backend_resolved_multi_minpts",
        "graph_backend_resolved_multi_both",
        "n_eps",
        "n_minpts",
        "aggregation_fingerprint",
    ]
    if df_validos.empty or not metricas or any(col not in df_validos.columns for col in group_cols):
        df_agregado = pd.DataFrame()
        df_agregado.to_csv(output_csv, index=False)
        print("No valid rows to aggregate yet.", flush=True)
        return df_agregado

    df_agregado = (
        df_validos.groupby(group_cols, dropna=False)[metricas]
        .agg(["mean", "std"])
        .round(4)
    )
    df_agregado.columns = [
        f"{metric}_{'media' if stat == 'mean' else 'desvio'}"
        for metric, stat in df_agregado.columns
    ]
    df_agregado = df_agregado.reset_index()
    df_agregado.to_csv(output_csv, index=False)
    return df_agregado


def merge_shard_results(
    output_dir: Path,
    num_shards: int,
    expected_combinations: list[tuple[str, int, int]] | None = None,
    expected_implementation: str | None = None,
    expected_metadata: dict[str, Any] | None = None,
) -> pd.DataFrame:
    validate_shard_args(0, num_shards)
    frames = []
    missing_paths: list[Path] = []
    configuration_fingerprints: set[str] = set()
    for shard_index in range(num_shards):
        suffix = shard_suffix(shard_index, num_shards) if num_shards > 1 else ""
        shard_csv = output_dir / f"resultados_brutos_cuml_justo{suffix}.csv"
        if shard_csv.exists():
            print("Merging shard:", shard_csv, flush=True)
            frame = simplify_results_df(pd.read_csv(shard_csv))
            if frame["erro"].notna().any():
                raise RuntimeError(
                    f"Shard {shard_index} contains failed benchmark rows: {shard_csv}"
                )
            expected_keys: set[tuple[str, int, int]] | None = None
            if expected_combinations is not None:
                expected_keys = set(
                    select_shard(
                        expected_combinations, shard_index, num_shards
                    )
                )
            if expected_implementation is not None and not frame.empty:
                observed_implementations = set(
                    frame["implementation"].dropna().astype(str)
                )
                if observed_implementations != {expected_implementation}:
                    raise RuntimeError(
                        f"Shard {shard_index} implementation mismatch: "
                        f"expected={expected_implementation} "
                        f"observed={sorted(observed_implementations)}"
                    )
            if expected_keys is not None:
                observed_keys = {
                    (str(row.dataset), int(row.N), int(row.repeticao))
                    for row in frame.itertuples()
                }
                if observed_keys != expected_keys or len(frame) != len(expected_keys):
                    missing_keys = sorted(expected_keys - observed_keys)
                    extra_keys = sorted(observed_keys - expected_keys)
                    raise RuntimeError(
                        f"Shard {shard_index} is incomplete or incompatible: "
                        f"expected_rows={len(expected_keys)} actual_rows={len(frame)} "
                        f"missing={missing_keys[:5]} extra={extra_keys[:5]}"
                    )
            if expected_metadata is not None and not frame.empty:
                for column, expected in expected_metadata.items():
                    if column not in frame.columns:
                        raise RuntimeError(
                            f"Shard {shard_index} omitted required metadata {column}"
                        )
                    observed = set(frame[column].dropna().astype(str).str.lower())
                    expected_text = str(expected).lower()
                    if observed != {expected_text}:
                        raise RuntimeError(
                            f"Shard {shard_index} metadata mismatch for {column}: "
                            f"expected={expected_text} observed={sorted(observed)}"
                        )
            configuration_fingerprints.update(
                frame["configuration_fingerprint"].dropna().astype(str)
            )
            frames.append(frame)
        else:
            print("Missing shard CSV:", shard_csv, flush=True)
            missing_paths.append(shard_csv)

    raw_csv = output_dir / "resultados_brutos_cuml_justo.csv"
    aggregate_csv = output_dir / "resultados_agregados_cuml_justo.csv"

    if missing_paths:
        raise FileNotFoundError(
            "Cannot merge an incomplete shard set; missing: "
            + ", ".join(str(path) for path in missing_paths)
        )
    if any(not frame.empty for frame in frames) and len(
        configuration_fingerprints
    ) != 1:
        raise RuntimeError(
            "Shards do not share exactly one configuration fingerprint: "
            f"{sorted(configuration_fingerprints)}"
        )

    df_merged = simplify_results_df(pd.concat(frames, ignore_index=True))
    df_merged = df_merged.drop_duplicates(
        [
            "dataset",
            "N",
            "repeticao",
            "implementation",
            "aggregation_fingerprint",
        ],
        keep="last",
    )
    df_merged = df_merged.sort_values(
        ["N", "dataset", "implementation", "repeticao"]
    ).reset_index(drop=True)
    df_merged.to_csv(raw_csv, index=False)
    aggregate_results(df_merged, aggregate_csv)
    print("Merged raw results:", raw_csv, flush=True)
    print("Merged aggregated results:", aggregate_csv, flush=True)
    return df_merged


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run DBSCAN CUDA multi-parameter benchmark on a GPU cluster.")
    parser.add_argument(
        "--implementation",
        choices=IMPLEMENTATION_CHOICES,
        default=os.environ.get("DBSCAN_IMPLEMENTATION", "experimental"),
        help=(
            "Custom CUDA implementation(s) to benchmark "
            "(default: DBSCAN_IMPLEMENTATION or experimental)."
        ),
    )
    parser.add_argument(
        "--cuml-based-bin",
        type=Path,
        default=Path("cuml_based/build/cuml_based_dbscan"),
        help="Prebuilt independent cuML-based DBSCAN executable.",
    )
    parser.add_argument(
        "--distance-backend",
        choices=("auto", "direct", "tiled", "cublas"),
        default=os.environ.get("DBSCAN_DISTANCE_BACKEND", "auto"),
        help=(
            "Distance kernel for cuml_based "
            "(default: DBSCAN_DISTANCE_BACKEND or auto)."
        ),
    )
    parser.add_argument(
        "--graph-backend",
        choices=("auto", "csr", "packed", "streaming"),
        default=os.environ.get("DBSCAN_GRAPH_BACKEND", "auto"),
        help=(
            "Graph materialization strategy for cuml_based "
            "(default: DBSCAN_GRAPH_BACKEND or auto)."
        ),
    )
    parser.add_argument("--notebook", type=Path, default=Path("dbscan_multi_minpoints_multi_eps.ipynb"))
    parser.add_argument(
        "--cuda-source-file",
        type=Path,
        default=None,
        help="Optional .cu file. Defaults to cluster_ufv/dbscan_multi_baixo_nivel.cu when it exists.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/dbscan_cluster"))
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument(
        "--datasets",
        default=os.environ.get("DBSCAN_DATASETS", ",".join(DEFAULT_DATASETS)),
    )
    parser.add_argument(
        "--n-points",
        default=os.environ.get(
            "DBSCAN_N_POINTS", "4000,16000,256000,512000,1000000"
        ),
    )
    parser.add_argument(
        "--repeticoes",
        type=int,
        default=int(os.environ.get("DBSCAN_REPETICOES", "3")),
    )
    parser.add_argument(
        "--n-eps", type=int, default=int(os.environ.get("DBSCAN_N_EPS", "3"))
    )
    parser.add_argument(
        "--n-minpts",
        type=int,
        default=int(os.environ.get("DBSCAN_N_MINPTS", "4")),
    )
    parser.add_argument(
        "--seed", type=int, default=int(os.environ.get("DBSCAN_SEED", "42"))
    )
    parser.add_argument(
        "--cuda-arch",
        default=os.environ.get("DBSCAN_CUDA_ARCH"),
        help="CUDA compute capability used to compile the experimental binary (for example 80).",
    )
    parser.add_argument("--timeout-kernel-s", type=int, default=int(os.environ.get("DBSCAN_TIMEOUT_KERNEL_S", "7200")))
    parser.add_argument("--profile-nvprof", action="store_true")
    parser.add_argument("--print-nvprof", action="store_true")
    parser.add_argument("--nvprof-dir", type=Path, default=None)
    warmup_group = parser.add_mutually_exclusive_group()
    warmup_group.add_argument(
        "--warmup-cuda",
        dest="warmup_cuda",
        action="store_true",
        default=True,
        help="Run and discard a CUDA warm-up pass (benchmark default).",
    )
    warmup_group.add_argument(
        "--no-warmup-cuda",
        dest="warmup_cuda",
        action="store_false",
        help="Disable warm-up only for cuml_based runs that also use --skip-cuml.",
    )
    parser.add_argument(
        "--validate-kernel-outputs",
        action="store_true",
        help="Read labels/core outputs and validate their shape and core mask.",
    )
    parser.add_argument(
        "--retain-kernel-output-mode",
        choices=KERNEL_OUTPUT_RETENTION_MODES,
        default=os.environ.get("DBSCAN_RETAIN_KERNEL_OUTPUT_MODE", "none"),
        help=(
            "Keep validated labels/core files only for the selected mode "
            "(default: DBSCAN_RETAIN_KERNEL_OUTPUT_MODE or none)."
        ),
    )
    parser.add_argument(
        "--skip-cuml",
        action="store_true",
        default=os.environ.get("DBSCAN_SKIP_CUML", "0") == "1",
    )
    parser.add_argument(
        "--require-cuml",
        action="store_true",
        help="Compatibility flag: cuML is already required unless --skip-cuml is used.",
    )
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--shard-index", type=int, default=int(os.environ.get("DBSCAN_SHARD_INDEX", "0")))
    parser.add_argument("--num-shards", type=int, default=int(os.environ.get("DBSCAN_NUM_SHARDS", "1")))
    parser.add_argument(
        "--output-suffix",
        default=None,
        help="Optional suffix for raw/aggregate CSV names. Defaults to _shardXX_of_YY when num-shards > 1.",
    )
    parser.add_argument(
        "--merge-only",
        action="store_true",
        help="Only merge shard CSVs in output-dir and rebuild the final aggregate CSV.",
    )
    args = parser.parse_args()
    if args.implementation not in IMPLEMENTATION_CHOICES:
        parser.error(
            "DBSCAN_IMPLEMENTATION/--implementation must be "
            + ", ".join(IMPLEMENTATION_CHOICES)
        )
    if args.distance_backend not in ("auto", "direct", "tiled", "cublas"):
        parser.error(
            "DBSCAN_DISTANCE_BACKEND/--distance-backend must be "
            "auto, direct, tiled, or cublas"
        )
    if args.graph_backend not in ("auto", "csr", "packed", "streaming"):
        parser.error(
            "DBSCAN_GRAPH_BACKEND/--graph-backend must be "
            "auto, csr, packed, or streaming"
        )
    if args.n_eps < 1:
        parser.error("--n-eps must be >= 1")
    if args.n_minpts < 1:
        parser.error("--n-minpts must be >= 1")
    if args.repeticoes < 1:
        parser.error("--repeticoes must be >= 1")
    if args.skip_cuml and args.require_cuml:
        parser.error("--skip-cuml and --require-cuml are mutually exclusive")
    if (
        args.retain_kernel_output_mode != "none"
        and not args.validate_kernel_outputs
    ):
        parser.error(
            "--retain-kernel-output-mode requires --validate-kernel-outputs"
        )
    return args


def main() -> int:
    args = parse_args()
    validate_shard_args(args.shard_index, args.num_shards)
    implementations = selected_implementations(args.implementation)
    if not args.merge_only and not args.warmup_cuda and (
        implementations != ("cuml_based",) or not args.skip_cuml
    ):
        raise ValueError(
            "--no-warmup-cuda is only supported for "
            "--implementation cuml_based together with --skip-cuml; "
            "the experimental and individual-cuML baselines always warm up"
        )
    script_dir = Path(__file__).resolve().parent
    args.runner_identity = file_identity(Path(__file__).resolve())
    project_dir = Path.cwd()
    notebook_path = args.notebook if args.notebook.is_absolute() else project_dir / args.notebook
    output_dir = args.output_dir if args.output_dir.is_absolute() else project_dir / args.output_dir
    work_dir = args.work_dir or output_dir / "work"
    work_dir = work_dir if work_dir.is_absolute() else project_dir / work_dir
    data_dir = work_dir / "data"
    if args.nvprof_dir is None:
        args.nvprof_dir = output_dir / "nvprof"
    else:
        args.nvprof_dir = args.nvprof_dir if args.nvprof_dir.is_absolute() else project_dir / args.nvprof_dir
    output_suffix = args.output_suffix
    if output_suffix is None:
        output_suffix = shard_suffix(args.shard_index, args.num_shards) if args.num_shards > 1 else ""

    output_dir.mkdir(parents=True, exist_ok=True)

    if args.merge_only:
        merge_datasets = parse_csv_list(args.datasets, str)
        merge_n_points = parse_csv_list(args.n_points, int)
        expected_combinations = [
            (dataset, n, repetition)
            for n in merge_n_points
            for dataset in merge_datasets
            for repetition in range(args.repeticoes)
        ]
        df_merged = merge_shard_results(
            output_dir,
            args.num_shards,
            expected_combinations=expected_combinations,
            expected_implementation=args.implementation,
            expected_metadata={
                "seed": args.seed,
                "n_eps": args.n_eps,
                "n_minpts": args.n_minpts,
                "warmup_cuda": args.warmup_cuda,
                "distance_backend_requested": args.distance_backend,
                "graph_backend_requested": args.graph_backend,
                "cuml_available": not args.skip_cuml,
            },
        )
        n_erros = int(df_merged["erro"].notna().sum()) if "erro" in df_merged.columns else 0
        print(f"Merged rows: {len(df_merged)} | rows with error: {n_erros}", flush=True)
        return 0 if len(df_merged) > 0 and n_erros == 0 else 2

    work_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    cuml_available, cu_dbscan, cupy_module = load_cuml(
        args.skip_cuml, args.require_cuml or not args.skip_cuml
    )
    args.cuml_available = cuml_available
    cuml_module = sys.modules.get("cuml")
    args.cuml_version = (
        getattr(cuml_module, "__version__", "unknown") if cuml_available else None
    )
    args.cupy_version = (
        getattr(cupy_module, "__version__", "unknown") if cuml_available else None
    )
    args.gpu_identity = detect_gpu_identity(cupy_module)
    print(
        "gpu_identity:",
        json.dumps(args.gpu_identity, sort_keys=True, separators=(",", ":")),
        flush=True,
    )

    checkpoint_csv = output_dir / f"resultados_brutos_cuml_justo{output_suffix}.csv"
    aggregate_csv = output_dir / f"resultados_agregados_cuml_justo{output_suffix}.csv"
    cuda_src = work_dir / "dbscan_multi_baixo_nivel.cu"
    experimental_build_metadata = (
        work_dir / "dbscan_multi_baixo_nivel.build.json"
    )
    cuda_bin: Path | None = (
        work_dir / "dbscan_multi_baixo_nivel"
        if "experimental" in implementations
        else None
    )
    cuml_based_bin: Path | None = None
    if "cuml_based" in implementations:
        cuml_based_bin = resolve_binary_path(
            args.cuml_based_bin, project_dir, script_dir
        )
        if not cuml_based_bin.is_file():
            raise FileNotFoundError(
                "Prebuilt cuML-based binary not found: "
                f"{cuml_based_bin}. Build it once before starting the benchmark "
                "or pass --cuml-based-bin."
            )
        if os.name != "nt" and not os.access(cuml_based_bin, os.X_OK):
            raise PermissionError(
                f"cuML-based binary is not executable: {cuml_based_bin}"
            )
        args.cuml_based_bin = cuml_based_bin
        args.cuml_based_binary_identity = file_identity(cuml_based_bin)

    print("project_dir:", project_dir, flush=True)
    print("script_dir:", script_dir, flush=True)
    print("implementation:", args.implementation, flush=True)
    if cuml_based_bin is not None:
        print("cuml_based_bin:", cuml_based_bin, flush=True)
    print("notebook:", notebook_path if notebook_path.exists() else "not found; local files will be used", flush=True)
    print("output_dir:", output_dir, flush=True)
    print("work_dir:", work_dir, flush=True)
    print("checkpoint_csv:", checkpoint_csv, flush=True)
    if args.profile_nvprof:
        print("nvprof_dir:", args.nvprof_dir, flush=True)
    print(f"shard: {args.shard_index + 1}/{args.num_shards}", flush=True)

    notebook = load_notebook(notebook_path) if notebook_path.exists() else None
    if "experimental" in implementations:
        if args.cuda_source_file is not None:
            cuda_source_file = (
                args.cuda_source_file
                if args.cuda_source_file.is_absolute()
                else project_dir / args.cuda_source_file
            )
            print("cuda_source_file:", cuda_source_file, flush=True)
            copy_cuda_source(cuda_source_file, cuda_src)
        elif (script_dir / "dbscan_multi_baixo_nivel.cu").exists():
            cuda_source_file = script_dir / "dbscan_multi_baixo_nivel.cu"
            print("cuda_source_file:", cuda_source_file, flush=True)
            copy_cuda_source(cuda_source_file, cuda_src)
        else:
            if notebook is None:
                raise RuntimeError(
                    "Could not find dbscan_multi_baixo_nivel.cu and no notebook "
                    "was provided for fallback"
                )
            print(
                "cuda_source_file: extracted from notebook %%writefile cell",
                flush=True,
            )
            write_cuda_source(notebook, cuda_src)
        args.experimental_source_identity = file_identity(cuda_src)
        if args.cuda_arch:
            args.cuda_arch = str(args.cuda_arch).strip().replace(".", "")
            if not args.cuda_arch.isdigit():
                raise ValueError(
                    f"Invalid CUDA architecture {args.cuda_arch!r}; use digits such as 80"
                )
        elif not args.no_compile:
            raise ValueError(
                "Compiling the experimental implementation requires "
                "--cuda-arch or DBSCAN_CUDA_ARCH; no GPU architecture is assumed"
            )

        assert cuda_bin is not None
        cuda_bin = resolve_binary_path(cuda_bin, project_dir, script_dir)
        trusted_metadata: dict[str, Any] | None = None
        if not args.no_compile:
            nvcc_version = subprocess.run(
                ["nvcc", "--version"],
                capture_output=True,
                text=True,
                check=True,
                timeout=30,
            )
            args.nvcc_identity = stable_fingerprint(
                {
                    "stdout": nvcc_version.stdout,
                    "stderr": nvcc_version.stderr,
                }
            )
            assert args.cuda_arch is not None
            trusted_metadata = trusted_experimental_build_metadata(
                experimental_build_metadata,
                cuda_bin,
                args.experimental_source_identity,
                requested_arch=args.cuda_arch,
                required_nvcc_identity=args.nvcc_identity,
            )
            if trusted_metadata is None:
                compile_cuda(cuda_src, cuda_bin, args.cuda_arch)
            else:
                print(
                    "Reusing compatible experimental binary:",
                    cuda_bin,
                    flush=True,
                )
        if not cuda_bin.is_file():
            raise FileNotFoundError(
                f"Experimental CUDA binary not found: {cuda_bin}. "
                "Remove --no-compile or provide a previously compiled work directory."
            )
        if os.name != "nt" and not os.access(cuda_bin, os.X_OK):
            raise PermissionError(
                f"Experimental CUDA binary is not executable: {cuda_bin}"
            )
        args.experimental_binary_identity = file_identity(cuda_bin)
        if args.no_compile:
            trusted_metadata = trusted_experimental_build_metadata(
                experimental_build_metadata,
                cuda_bin,
                args.experimental_source_identity,
                requested_arch=args.cuda_arch,
                required_nvcc_identity=None,
            )
            if trusted_metadata is not None:
                args.cuda_arch = str(trusted_metadata["cuda_arch"])
                args.nvcc_identity = trusted_metadata.get("nvcc_identity")
                args.experimental_aggregation_identity = trusted_metadata[
                    "aggregation_identity"
                ]
            else:
                # An unrecorded prebuilt executable can only be identified by
                # its exact bytes; distinct stale binaries must not aggregate.
                args.experimental_aggregation_identity = (
                    args.experimental_binary_identity
                )
        elif trusted_metadata is not None:
            args.experimental_aggregation_identity = trusted_metadata[
                "aggregation_identity"
            ]
        else:
            # Per-shard builds can differ only because absolute source paths
            # are embedded in ELF/debug metadata. Source+arch is stable.
            assert args.cuda_arch is not None
            compile_flags = experimental_compile_flags(args.cuda_arch)
            args.experimental_aggregation_identity = stable_fingerprint(
                {
                    "source": args.experimental_source_identity,
                    "cuda_arch": args.cuda_arch,
                    "compile_flags": compile_flags,
                    "nvcc": args.nvcc_identity,
                }
            )
            metadata = {
                "schema": 1,
                "source_identity": args.experimental_source_identity,
                "binary_identity": args.experimental_binary_identity,
                "aggregation_identity": args.experimental_aggregation_identity,
                "cuda_arch": args.cuda_arch,
                "compile_flags": compile_flags,
                "nvcc_identity": args.nvcc_identity,
            }
            metadata_tmp = experimental_build_metadata.with_suffix(
                experimental_build_metadata.suffix + ".tmp"
            )
            metadata_tmp.write_text(
                json.dumps(metadata, sort_keys=True, indent=2) + "\n",
                encoding="utf-8",
            )
            metadata_tmp.replace(experimental_build_metadata)

    namespace: dict[str, Any] = {
        "np": np,
        "pd": pd,
        "re": re,
        "time": time,
        "Path": Path,
        "plt": plt,
        "make_blobs": make_blobs,
        "make_moons": make_moons,
        "make_circles": make_circles,
        "NearestNeighbors": NearestNeighbors,
        "SEED": args.seed,
        "RUN_MODE": "cluster_gpu",
    }
    install_dataset_helpers(script_dir, notebook, namespace)
    dataset_helper_file = script_dir / "datasets_sinteticos.py"
    if dataset_helper_file.is_file():
        args.dataset_helper_identity = file_identity(dataset_helper_file)
    elif notebook_path.is_file():
        args.dataset_helper_identity = file_identity(notebook_path)

    run_checkpoint_fingerprint = checkpoint_fingerprint(args)
    print("checkpoint_fingerprint:", run_checkpoint_fingerprint, flush=True)

    datasets = parse_csv_list(args.datasets, str)
    n_points = parse_csv_list(args.n_points, int)
    todas_combinacoes = [(dataset, n, rep) for n in n_points for dataset in datasets for rep in range(args.repeticoes)]
    combinacoes = select_shard(todas_combinacoes, args.shard_index, args.num_shards)
    total_global = len(todas_combinacoes)
    total_execucoes = len(combinacoes)
    chaves_planejadas = set(combinacoes)
    print(f"planned combinations in this shard: {total_execucoes}/{total_global}", flush=True)

    resultados: list[dict[str, Any]] = []
    chaves_ja_feitas: set[tuple[str, int, int]] = set()

    if not args.no_resume and checkpoint_csv.exists():
        df_checkpoint = pd.read_csv(checkpoint_csv)
        erros_ignorados = 0
        fingerprints_ignorados = 0
        parametros_ignorados = 0
        artefatos_ignorados = 0
        for _, row in df_checkpoint.iterrows():
            try:
                chave = (str(row["dataset"]), int(row["N"]), int(row["repeticao"]))
            except Exception:
                continue
            if "erro" in df_checkpoint.columns and pd.notna(row.get("erro")):
                erros_ignorados += 1
                continue
            if str(row.get("checkpoint_fingerprint", "")) != run_checkpoint_fingerprint:
                fingerprints_ignorados += 1
                continue
            if not checkpoint_parameter_fingerprint_matches(row, args):
                parametros_ignorados += 1
                continue
            if not retained_checkpoint_outputs_are_complete(
                data_dir, chave[0], chave[1], chave[2], args
            ):
                artefatos_ignorados += 1
                continue
            if chave in chaves_planejadas and chave not in chaves_ja_feitas:
                resultados.append(row.to_dict())
                chaves_ja_feitas.add(chave)
        print(f"Resuming checkpoint: {len(chaves_ja_feitas)}/{total_execucoes} done.", flush=True)
        if erros_ignorados:
            print(f"Checkpoint rows with previous errors will be retried: {erros_ignorados}", flush=True)
        if fingerprints_ignorados:
            print(
                "Checkpoint rows from different seed/parameters/implementation "
                f"will be retried: {fingerprints_ignorados}",
                flush=True,
            )
        if parametros_ignorados:
            print(
                "Checkpoint rows with missing or inconsistent effective "
                f"parameter fingerprints will be retried: {parametros_ignorados}",
                flush=True,
            )
        if artefatos_ignorados:
            print(
                "Checkpoint rows with missing or incorrectly sized retained "
                f"kernel outputs will be retried: {artefatos_ignorados}",
                flush=True,
            )

    for contador, (dataset, n_samples, rep) in enumerate(combinacoes, start=1):
        chave = (dataset, n_samples, rep)
        if chave in chaves_ja_feitas:
            print(f"[{contador}/{total_execucoes}] skip checkpoint dataset={dataset} N={n_samples} rep={rep+1}/{args.repeticoes}", flush=True)
            continue

        print(f"[{contador}/{total_execucoes}] dataset={dataset} N={n_samples} rep={rep+1}/{args.repeticoes}", flush=True)
        try:
            linha = execute_experiment(
                dataset,
                n_samples,
                rep,
                namespace,
                args,
                data_dir,
                cuda_bin,
                cuml_available,
                cu_dbscan,
                cupy_module,
                cuml_based_bin,
            )
            resultados.append(linha)
        except Exception as exc:
            print(f"  ERROR: {exc}", flush=True)
            resultados.append(
                {
                    "dataset": dataset,
                    "N": n_samples,
                    "repeticao": rep,
                    "implementation": args.implementation,
                    "implementations_executed": ",".join(implementations),
                    "seed": args.seed,
                    "warmup_cuda": args.warmup_cuda,
                    "distance_backend_requested": args.distance_backend,
                    "graph_backend_requested": args.graph_backend,
                    "cuml_available": cuml_available,
                    "n_eps": args.n_eps,
                    "n_minpts": args.n_minpts,
                    "n_config_grid": args.n_eps * args.n_minpts,
                    "checkpoint_fingerprint": run_checkpoint_fingerprint,
                    "erro": str(exc),
                }
            )
        chaves_ja_feitas.add(chave)
        save_checkpoint(resultados, checkpoint_csv)
        print("  checkpoint saved:", checkpoint_csv, flush=True)

    df_resultados = save_checkpoint(resultados, checkpoint_csv)
    aggregate_results(df_resultados, aggregate_csv)
    n_erros = int(df_resultados["erro"].notna().sum()) if "erro" in df_resultados.columns else 0
    print(f"Completed rows: {len(df_resultados)} | rows with error: {n_erros}", flush=True)
    print("Raw results:", checkpoint_csv, flush=True)
    print("Aggregated results:", aggregate_csv, flush=True)
    return 0 if n_erros == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
