from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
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
        "distance_backend": "auto",
        "graph_backend": "auto",
        "warmup_cuda": True,
        "skip_cuml": False,
        "cuml_available": True,
        "cuml_version": "test-cuml",
        "cupy_version": "test-cupy",
        "profile_nvprof": False,
        "validate_kernel_outputs": True,
        "retain_kernel_output_mode": "none",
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
    other_distance_backend = fingerprint_args(distance_backend="tiled")
    other_graph_backend = fingerprint_args(graph_backend="streaming")
    retained_outputs = fingerprint_args(
        retain_kernel_output_mode="multi_minpts"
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
    assert runner.configuration_fingerprint(
        base
    ) != runner.configuration_fingerprint(other_distance_backend)
    assert runner.configuration_fingerprint(
        base
    ) != runner.configuration_fingerprint(other_graph_backend)
    assert runner.checkpoint_fingerprint(base) != runner.checkpoint_fingerprint(
        retained_outputs
    )


def test_compatible_experimental_build_metadata_is_reusable(tmp_path):
    binary = tmp_path / "dbscan_multi_baixo_nivel"
    binary.write_bytes(b"stable experimental ELF")
    binary.chmod(0o755)
    source_identity = "sha256:source"
    nvcc_identity = "sha256:nvcc"
    cuda_arch = "80"
    compile_flags = runner.experimental_compile_flags(cuda_arch)
    aggregation_identity = runner.stable_fingerprint(
        {
            "source": source_identity,
            "cuda_arch": cuda_arch,
            "compile_flags": compile_flags,
            "nvcc": nvcc_identity,
        }
    )
    metadata = tmp_path / "dbscan_multi_baixo_nivel.build.json"
    metadata.write_text(
        json.dumps(
            {
                "schema": 1,
                "source_identity": source_identity,
                "binary_identity": runner.file_identity(binary),
                "aggregation_identity": aggregation_identity,
                "cuda_arch": cuda_arch,
                "compile_flags": compile_flags,
                "nvcc_identity": nvcc_identity,
            }
        ),
        encoding="utf-8",
    )

    trusted = runner.trusted_experimental_build_metadata(
        metadata,
        binary,
        source_identity,
        requested_arch=cuda_arch,
        required_nvcc_identity=nvcc_identity,
    )
    assert trusted is not None
    assert trusted["aggregation_identity"] == aggregation_identity

    assert (
        runner.trusted_experimental_build_metadata(
            metadata,
            binary,
            "sha256:changed-source",
            requested_arch=cuda_arch,
            required_nvcc_identity=nvcc_identity,
        )
        is None
    )


def test_fixed_count_aliases_stay_empty_for_five_by_six():
    row = {
        "dataset": "d",
        "D": 2,
        "N": 10,
        "repeticao": 0,
        "implementation": "all",
        "distance_backend_requested": "auto",
        "distance_backend_resolved_multi_eps": "tiled",
        "distance_backend_resolved_multi_minpts": "tiled",
        "distance_backend_resolved_multi_both": "tiled",
        "graph_backend_requested": "auto",
        "graph_backend_resolved_multi_eps": "streaming",
        "graph_backend_resolved_multi_minpts": "streaming",
        "graph_backend_resolved_multi_both": "packed",
        "estimated_graph_density_multi_both": 0.375,
        "estimated_nnz_multi_both": 47,
        "graph_selection_reason_multi_both": "auto_multi_minpts_packed",
        "graph_density_sampled_pairs_multi_both": 130816,
        "estimated_packed_peak_bytes_multi_both": 8192,
        "estimated_csr_distance_evaluations_multi_both": 200,
        "csr_count_and_sum_ms_multi_both": 0.25,
        "workspace_bytes_multi_both": 4096,
        "distance_workspace_bytes_multi_both": 1024,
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
    assert result.loc[0, "distance_backend_requested"] == "auto"
    assert result.loc[0, "distance_backend_resolved_multi_both"] == "tiled"
    assert result.loc[0, "graph_backend_requested"] == "auto"
    assert result.loc[0, "graph_backend_resolved_multi_both"] == "packed"
    assert result.loc[0, "estimated_graph_density_multi_both"] == 0.375
    assert result.loc[0, "estimated_nnz_multi_both"] == 47
    assert (
        result.loc[0, "graph_selection_reason_multi_both"]
        == "auto_multi_minpts_packed"
    )
    assert result.loc[0, "graph_density_sampled_pairs_multi_both"] == 130816
    assert result.loc[0, "estimated_packed_peak_bytes_multi_both"] == 8192
    assert result.loc[0, "estimated_csr_distance_evaluations_multi_both"] == 200
    assert result.loc[0, "csr_count_and_sum_ms_multi_both"] == 0.25
    assert result.loc[0, "workspace_bytes_multi_both"] == 4096
    assert result.loc[0, "distance_workspace_bytes_multi_both"] == 1024


def test_merge_rejects_missing_shards():
    with pytest.raises(FileNotFoundError):
        runner.merge_shard_results(
            Path("__definitely_missing_dbscan_shards__"),
            2,
            expected_combinations=[("d", 10, 0)],
            expected_implementation="all",
            expected_metadata={"seed": 42},
        )


def test_merge_accepts_single_shard_filename_without_suffix(tmp_path):
    raw_csv = tmp_path / "resultados_brutos_cuml_justo.csv"
    pd.DataFrame(
        [
            {
                "dataset": "d",
                "D": 2,
                "N": 10,
                "repeticao": 0,
                "implementation": "all",
                "seed": 42,
                "n_eps": 3,
                "n_minpts": 4,
                "warmup_cuda": True,
                "distance_backend_requested": "auto",
                "cuml_available": True,
                "configuration_fingerprint": "configuration",
                "aggregation_fingerprint": "aggregation",
                "erro": np.nan,
            }
        ]
    ).to_csv(raw_csv, index=False)

    merged = runner.merge_shard_results(
        tmp_path,
        1,
        expected_combinations=[("d", 10, 0)],
        expected_implementation="all",
        expected_metadata={
            "seed": 42,
            "n_eps": 3,
            "n_minpts": 4,
            "warmup_cuda": True,
            "distance_backend_requested": "auto",
            "cuml_available": True,
        },
    )

    assert len(merged) == 1
    assert raw_csv.is_file()
    assert (tmp_path / "resultados_agregados_cuml_justo.csv").is_file()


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
        "DBSCAN_DISTANCE_BACKEND": "cublas",
        "DBSCAN_GRAPH_BACKEND": "streaming",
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
        args.distance_backend,
        args.graph_backend,
    ) == ("all", "x,y", "7,9", 2, 5, 6, 77, True, "cublas", "streaming")


def test_explicit_distance_backend_metadata_must_be_honored():
    metadata = {
        "mode": "multi_eps",
        "groups": "3",
        "cuda_warmup": "1",
        "implementation": "cuml_based",
        "generic_parameter_path": "1",
        "n_eps": "3",
        "n_minpts": "1",
        "final_relabel": "0",
        "distance_backend_requested": "tiled",
        "distance_backend_resolved": "direct",
        "graph_backend_requested": "auto",
        "graph_backend_resolved": "streaming",
        "event_total_ms": "1.0",
        "neighborhood_ms": "0.4",
        "core_marking_ms": "0.1",
        "graph_or_union_ms": "0.4",
        "border_assignment_ms": "0.1",
    }
    with pytest.raises(RuntimeError, match="was not honored"):
        runner.validate_mode_metadata(
            metadata,
            "cuml_based",
            "multi_eps",
            3,
            1,
            True,
            "tiled",
        )


def test_cublas_distance_backend_metadata_is_accepted():
    metadata = {
        "mode": "multi_eps",
        "groups": "3",
        "cuda_warmup": "1",
        "implementation": "cuml_based",
        "generic_parameter_path": "1",
        "n_eps": "3",
        "n_minpts": "1",
        "final_relabel": "0",
        "distance_backend_requested": "cublas",
        "distance_backend_resolved": "cublas",
        "graph_backend_requested": "auto",
        "graph_backend_resolved": "streaming",
        "event_total_ms": "1.0",
        "neighborhood_ms": "0.4",
        "core_marking_ms": "0.1",
        "graph_or_union_ms": "0.4",
        "border_assignment_ms": "0.1",
    }

    runner.validate_mode_metadata(
        metadata,
        "cuml_based",
        "multi_eps",
        3,
        1,
        True,
        "cublas",
    )


def test_explicit_graph_backend_metadata_must_be_honored():
    metadata = {
        "mode": "multi_eps",
        "groups": "3",
        "cuda_warmup": "1",
        "implementation": "cuml_based",
        "generic_parameter_path": "1",
        "n_eps": "3",
        "n_minpts": "1",
        "final_relabel": "0",
        "distance_backend_requested": "direct",
        "distance_backend_resolved": "direct",
        "graph_backend_requested": "streaming",
        "graph_backend_resolved": "csr",
        "event_total_ms": "1.0",
        "neighborhood_ms": "0.4",
        "core_marking_ms": "0.1",
        "graph_or_union_ms": "0.4",
        "border_assignment_ms": "0.1",
    }
    with pytest.raises(RuntimeError, match="was not honored"):
        runner.validate_mode_metadata(
            metadata,
            "cuml_based",
            "multi_eps",
            3,
            1,
            True,
            "direct",
            "streaming",
        )


def test_invalid_distance_backend_environment_is_rejected(monkeypatch):
    with patch.dict(
        os.environ, {"DBSCAN_DISTANCE_BACKEND": "invalid"}, clear=False
    ):
        monkeypatch.setattr(
            sys, "argv", ["run_dbscan_cluster.py", "--merge-only"]
        )
        with pytest.raises(SystemExit):
            runner.parse_args()


def test_invalid_graph_backend_environment_is_rejected(monkeypatch):
    with patch.dict(
        os.environ, {"DBSCAN_GRAPH_BACKEND": "invalid"}, clear=False
    ):
        monkeypatch.setattr(
            sys, "argv", ["run_dbscan_cluster.py", "--merge-only"]
        )
        with pytest.raises(SystemExit):
            runner.parse_args()


def test_backend_flags_are_passed_only_to_cuml_based():
    completed = [
        runner.subprocess.CompletedProcess(
            [], 0, "event_total_ms=1 implementation=cuml_based\n", ""
        ),
        runner.subprocess.CompletedProcess(
            [], 0, "event_total_ms=1 implementation=experimental\n", ""
        ),
    ]
    x = np.asarray([[0.0], [1.0]], dtype=np.float32)

    class NoWriteArray:
        def tofile(self, _path):
            return None

    no_write_dir = Path("__runner_contract_no_write_2026__")
    with (
        patch.object(runner.np, "ascontiguousarray", return_value=NoWriteArray()),
        patch.object(runner.subprocess, "run", side_effect=completed) as run,
    ):
        runner.run_kernel_cuda(
            "seq",
            x,
            [1.0, 1],
            "cuml",
            no_write_dir,
            Path("cuml_based_dbscan"),
            30,
            False,
            False,
            False,
            None,
            implementation="cuml_based",
            distance_backend="tiled",
            graph_backend="streaming",
        )
        runner.run_kernel_cuda(
            "seq",
            x,
            [1.0, 1],
            "experimental",
            no_write_dir,
            Path("experimental_dbscan"),
            30,
            False,
            False,
            False,
            None,
            implementation="experimental",
            distance_backend="tiled",
            graph_backend="streaming",
        )

    cuml_command = run.call_args_list[0].args[0]
    experimental_command = run.call_args_list[1].args[0]
    backend_index = cuml_command.index("--distance-backend")
    assert cuml_command[backend_index + 1] == "tiled"
    graph_backend_index = cuml_command.index("--graph-backend")
    assert cuml_command[graph_backend_index + 1] == "streaming"
    assert "--distance-backend" not in experimental_command
    assert "--graph-backend" not in experimental_command


def test_successful_retained_kernel_outputs_survive_but_input_is_removed(
    tmp_path,
):
    x = np.asarray([[0.0], [1.0]], dtype=np.float32)

    def successful_run(argv, **_kwargs):
        np.asarray([0, 1, 0, 1], dtype=np.int32).tofile(argv[3])
        np.ones(4, dtype=np.int32).tofile(argv[4])
        return runner.subprocess.CompletedProcess(
            argv,
            0,
            "event_total_ms=1 groups=2 implementation=cuml_based\n",
            "",
        )

    with patch.object(runner.subprocess, "run", side_effect=successful_run):
        runner.run_kernel_cuda(
            "multi_minpts",
            x,
            [0.5, 2, 1, 2],
            "case_cuml_based_multi_minpts",
            tmp_path,
            Path("cuml_based_dbscan"),
            30,
            False,
            False,
            False,
            None,
            implementation="cuml_based",
            validate_outputs=True,
            retain_outputs=True,
        )

    assert not (tmp_path / "X_case_cuml_based_multi_minpts.bin").exists()
    assert (tmp_path / "labels_case_cuml_based_multi_minpts.bin").stat().st_size == 16
    assert (tmp_path / "core_case_cuml_based_multi_minpts.bin").stat().st_size == 16


def test_failed_kernel_never_retains_output_files(tmp_path):
    x = np.asarray([[0.0], [1.0]], dtype=np.float32)

    def failed_run(argv, **_kwargs):
        np.asarray([0, 1, 0, 1], dtype=np.int32).tofile(argv[3])
        np.ones(4, dtype=np.int32).tofile(argv[4])
        return runner.subprocess.CompletedProcess(argv, 2, "", "kernel failed")

    with (
        patch.object(runner.subprocess, "run", side_effect=failed_run),
        pytest.raises(RuntimeError, match="kernel failed"),
    ):
        runner.run_kernel_cuda(
            "multi_minpts",
            x,
            [0.5, 2, 1, 2],
            "failed_cuml_based_multi_minpts",
            tmp_path,
            Path("cuml_based_dbscan"),
            30,
            False,
            False,
            False,
            None,
            implementation="cuml_based",
            validate_outputs=True,
            retain_outputs=True,
        )

    for prefix in ("X", "labels", "core"):
        assert not (tmp_path / f"{prefix}_failed_cuml_based_multi_minpts.bin").exists()


def test_retention_is_applied_only_to_the_selected_kernel_mode():
    args = argparse.Namespace(
        timeout_kernel_s=30,
        profile_nvprof=False,
        print_nvprof=False,
        warmup_cuda=False,
        nvprof_dir=None,
        validate_kernel_outputs=True,
        distance_backend="auto",
        graph_backend="auto",
        retain_kernel_output_mode="multi_minpts",
    )
    with (
        patch.object(runner, "run_kernel_cuda", return_value={}) as run,
        patch.object(runner, "validate_mode_metadata"),
    ):
        runner.run_implementation_modes(
            "cuml_based",
            Path("cuml_based_dbscan"),
            np.zeros((2, 1), dtype=np.float32),
            [0.1, 0.2],
            [1, 2],
            0.1,
            1,
            "case",
            Path("data"),
            args,
        )

    assert [
        call.kwargs["retain_outputs"] for call in run.call_args_list
    ] == [False, True, False]


def test_invalid_metadata_removes_retained_kernel_outputs(tmp_path):
    args = argparse.Namespace(
        timeout_kernel_s=30,
        profile_nvprof=False,
        print_nvprof=False,
        warmup_cuda=False,
        nvprof_dir=None,
        validate_kernel_outputs=True,
        distance_backend="auto",
        graph_backend="auto",
        retain_kernel_output_mode="multi_minpts",
    )

    def run_kernel(_mode, _x, _mode_args, tag, data_dir, *_args, **kwargs):
        if kwargs["retain_outputs"]:
            np.zeros(4, dtype=np.int32).tofile(data_dir / f"labels_{tag}.bin")
            np.zeros(4, dtype=np.int32).tofile(data_dir / f"core_{tag}.bin")
        return {}

    with (
        patch.object(runner, "run_kernel_cuda", side_effect=run_kernel),
        patch.object(
            runner,
            "validate_mode_metadata",
            side_effect=[None, RuntimeError("invalid metadata")],
        ),
        pytest.raises(RuntimeError, match="invalid metadata"),
    ):
        runner.run_implementation_modes(
            "cuml_based",
            Path("cuml_based_dbscan"),
            np.zeros((2, 1), dtype=np.float32),
            [0.1, 0.2],
            [1, 2],
            0.1,
            1,
            "case",
            tmp_path,
            args,
        )

    assert not (tmp_path / "labels_case_cuml_based_multi_minpts.bin").exists()
    assert not (tmp_path / "core_case_cuml_based_multi_minpts.bin").exists()


def test_checkpoint_retention_requires_exact_multi_minpts_artifacts(tmp_path):
    args = argparse.Namespace(
        implementation="cuml_based",
        n_minpts=2,
        retain_kernel_output_mode="multi_minpts",
    )
    labels_path, core_path = runner.retained_kernel_output_paths(
        tmp_path, "dataset", 3, 0, "cuml_based", "multi_minpts"
    )

    assert not runner.retained_checkpoint_outputs_are_complete(
        tmp_path, "dataset", 3, 0, args
    )
    np.zeros(6, dtype=np.int32).tofile(labels_path)
    np.zeros(5, dtype=np.int32).tofile(core_path)
    assert not runner.retained_checkpoint_outputs_are_complete(
        tmp_path, "dataset", 3, 0, args
    )
    np.zeros(6, dtype=np.int32).tofile(core_path)
    assert runner.retained_checkpoint_outputs_are_complete(
        tmp_path, "dataset", 3, 0, args
    )


def test_checkpoint_rows_are_reused_only_after_retained_artifact_check():
    source = RUNNER_PATH.read_text(encoding="utf-8")
    resume_start = source.index("for _, row in df_checkpoint.iterrows():")
    resume_end = source.index("for contador, (dataset, n_samples, rep)", resume_start)
    resume_block = source[resume_start:resume_end]

    artifact_check = resume_block.index(
        "retained_checkpoint_outputs_are_complete("
    )
    row_reuse = resume_block.index("resultados.append(row.to_dict())")
    assert artifact_check < row_reuse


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
