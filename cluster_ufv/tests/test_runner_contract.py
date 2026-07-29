from __future__ import annotations

import argparse
import importlib.util
import math
import os
import sys
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest


RUNNER_PATH = Path(__file__).resolve().parents[1] / "run_dbscan_cluster.py"
SPEC = importlib.util.spec_from_file_location("dbscan_runner_under_test", RUNNER_PATH)
assert SPEC is not None and SPEC.loader is not None
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def fingerprint_args(**updates):
    values = {
        "seed": 42,
        "n_eps": 5,
        "n_minpts": 6,
        "implementation": "all",
        "warmup_cuda": True,
        "skip_cuml": False,
        "cuml_available": True,
        "cuml_version": "test-cuml",
        "cupy_version": "test-cupy",
        "profile_nvprof": False,
        "validate_kernel_outputs": True,
        "cuda_arch": "75",
        "gpu_identity": {"model": "GPU-A", "compute_capability": "7.5"},
        "runner_identity": "runner",
        "nvcc_identity": "nvcc",
        "experimental_source_identity": "source",
        "experimental_aggregation_identity": "semantic-build",
        "experimental_binary_identity": "elf-a",
        "cuml_based_binary_identity": "cuml-based-bin",
        "dataset_helper_identity": "dataset-helper",
    }
    values.update(updates)
    return argparse.Namespace(**values)


def test_runtime_eps_extension_is_distinct_and_sorted():
    values = runner.expand_eps_values([0.1, 0.2, 0.3], 7)
    assert len(values) == 7
    assert len(set(values)) == 7
    assert values == sorted(values)


def test_fingerprints_separate_resume_configuration_and_gpu_aggregation():
    base = fingerprint_args()
    other_elf = fingerprint_args(experimental_binary_identity="elf-b")
    other_gpu = fingerprint_args(
        gpu_identity={"model": "GPU-B", "compute_capability": "7.5"}
    )
    other_prebuilt = fingerprint_args(
        experimental_aggregation_identity="different-prebuilt"
    )

    assert runner.checkpoint_fingerprint(base) != runner.checkpoint_fingerprint(
        other_elf
    )
    assert runner.configuration_fingerprint(base) == runner.configuration_fingerprint(
        other_elf
    )
    assert runner.configuration_fingerprint(base) == runner.configuration_fingerprint(
        other_gpu
    )
    assert runner.aggregation_fingerprint(base) != runner.aggregation_fingerprint(
        other_gpu
    )
    assert runner.configuration_fingerprint(
        base
    ) != runner.configuration_fingerprint(other_prebuilt)


def test_fixed_count_aliases_stay_empty_for_five_by_six():
    row = {
        "dataset": "d",
        "D": 2,
        "N": 10,
        "repeticao": 0,
        "implementation": "all",
        "n_eps": 5,
        "n_minpts": 6,
        "checkpoint_fingerprint": "checkpoint",
        "configuration_fingerprint": "configuration",
        "aggregation_fingerprint": "aggregation",
        "erro": float("nan"),
        "tempo_cuml_multi_eps_ms": 10.0,
        "tempo_cuml_multi_minpts_ms": 11.0,
        "tempo_cuml_multi_both_ms": 12.0,
        "speedup_experimental_multi_eps_vs_cuml": 2.0,
    }
    result = runner.simplify_results_df(pd.DataFrame([row]))
    for column in (
        "tempo_cuml_multi_eps_3_chamadas_ms",
        "tempo_cuml_multi_minpts_4_chamadas_ms",
        "tempo_cuml_multi_both_12_chamadas_ms",
        "speedup_multi_eps_vs_cuml_3_eps",
    ):
        assert math.isnan(result.loc[0, column])


def test_merge_rejects_missing_shards():
    with pytest.raises(FileNotFoundError):
        runner.merge_shard_results(
            Path("__definitely_missing_dbscan_shards__"),
            2,
            expected_combinations=[("d", 10, 0)],
            expected_implementation="all",
            expected_metadata={"seed": 42},
        )


def test_cluster_environment_defaults_are_honored(monkeypatch):
    environment = {
        "DBSCAN_IMPLEMENTATION": "all",
        "DBSCAN_DATASETS": "x,y",
        "DBSCAN_N_POINTS": "7,9",
        "DBSCAN_REPETICOES": "2",
        "DBSCAN_N_EPS": "5",
        "DBSCAN_N_MINPTS": "6",
        "DBSCAN_SEED": "77",
        "DBSCAN_SKIP_CUML": "1",
    }
    with patch.dict(os.environ, environment, clear=False):
        monkeypatch.setattr(sys, "argv", ["run_dbscan_cluster.py", "--merge-only"])
        args = runner.parse_args()
    assert (
        args.implementation,
        args.datasets,
        args.n_points,
        args.repeticoes,
        args.n_eps,
        args.n_minpts,
        args.seed,
        args.skip_cuml,
    ) == ("all", "x,y", "7,9", 2, 5, 6, 77, True)


def test_gpu_fallback_never_treats_logical_cuda_ordinal_as_nvml_id():
    completed = [
        runner.subprocess.CompletedProcess([], 0, "595.97\n", ""),
        runner.subprocess.CompletedProcess([], 0, "GPU-A, 7.5, 595.97\n", ""),
    ]
    environment = {
        "CUDA_VISIBLE_DEVICES": "0",
        "SLURM_STEP_GPUS": "",
        "SLURM_JOB_GPUS": "",
        "NVIDIA_VISIBLE_DEVICES": "",
    }
    with (
        patch.dict(os.environ, environment, clear=False),
        patch.dict(sys.modules, {"cupy": None}),
        patch.object(runner.subprocess, "run", side_effect=completed) as run,
    ):
        identity = runner.detect_gpu_identity(None)

    fallback_command = run.call_args_list[1].args[0]
    assert "-i" not in fallback_command
    assert identity["driver_version"] == "595.97"


def test_gpu_fallback_prefers_slurm_physical_identifier():
    completed = [
        runner.subprocess.CompletedProcess([], 0, "595.97\n", ""),
        runner.subprocess.CompletedProcess([], 0, "GPU-B, 8.0, 595.97\n", ""),
    ]
    with (
        patch.dict(
            os.environ,
            {
                "CUDA_VISIBLE_DEVICES": "0",
                "SLURM_JOB_GPUS": "3",
                "SLURM_STEP_GPUS": "",
                "NVIDIA_VISIBLE_DEVICES": "",
            },
            clear=False,
        ),
        patch.dict(sys.modules, {"cupy": None}),
        patch.object(runner.subprocess, "run", side_effect=completed) as run,
    ):
        runner.detect_gpu_identity(None)

    fallback_command = run.call_args_list[1].args[0]
    index = fallback_command.index("-i")
    assert fallback_command[index + 1] == "3"
