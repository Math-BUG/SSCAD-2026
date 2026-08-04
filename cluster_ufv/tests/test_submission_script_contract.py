from __future__ import annotations

from pathlib import Path


CLUSTER_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = CLUSTER_ROOT / "cuml_based" / "scripts"


def script_text(name: str) -> str:
    return (SCRIPT_DIR / name).read_text(encoding="utf-8")


def test_full_wrapper_owns_shards_and_fails_closed_on_gpu_allocation():
    text = script_text("submit_full_benchmark.sbatch")

    assert '#SBATCH --gres=gpu:1' in text
    assert '[[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]' in text
    assert "unset SLURM_ARRAY_TASK_ID" in text
    assert "unset SLURM_ARRAY_JOB_ID" in text
    assert "nvidia-smi --query-gpu=index" not in text
    assert "refusing to use unallocated GPUs" in text
    assert 'export DBSCAN_SHARD_INDEX="${shard}"' in text


def test_full_wrapper_resolves_repository_outside_slurm_spool():
    text = script_text("submit_full_benchmark.sbatch")

    assert 'local submit_dir="${SLURM_SUBMIT_DIR:-${PWD}}"' in text
    assert '"${submit_dir}/cluster_ufv/cuml_based"' in text
    assert 'PROJECT_DIR="$(resolve_project_dir)"' in text
    assert 'SCRIPT_DIR="${PROJECT_DIR}/scripts"' in text
    assert 'source "${SCRIPT_DIR}/_cluster_common.sh"' in text
    assert 'dirname -- "${BASH_SOURCE[0]}"' not in text


def test_full_wrapper_protects_resume_and_strict_merge_contract():
    text = script_text("submit_full_benchmark.sbatch")

    assert "flock -n 9" in text
    assert "another job is already writing" in text
    assert "write_job_status 'RUNNING' 'running'" in text
    assert "DBSCAN_EXTRA_ARGS is disabled" in text
    assert "DBSCAN_OUTPUT_SUFFIX is disabled" in text
    assert 'export CUML_BASED_BUILD_DIR="${BUILD_DIR}"' in text
    assert 'RUN_BINARY="${RUN_BINARY_DIR}/cuml_based_dbscan"' in text
    assert 'export CUML_BASED_BINARY="${BINARY}"' in text
    assert 'bash "${WORKER_SCRIPT}"' in text
    assert "--merge-only" in text


def test_full_wrapper_runs_validation_before_benchmark_shards():
    text = script_text("submit_full_benchmark.sbatch")

    assert 'export DBSCAN_PREFLIGHT="${DBSCAN_PREFLIGHT:-1}"' in text
    assert "SMOKE_SKIP_BUILD=1" in text
    assert "SMOKE_REQUIRE_CUML=1" in text
    assert '--junitxml="${PREFLIGHT_DIR}/pytest.xml"' in text
    assert '"${PROJECT_DIR}/../tests"' in text
    assert "preflight pytest XML contains no tests" in text
    assert "preflight is incomplete:" in text
    assert text.index('bash "${SCRIPT_DIR}/run_smoke_test.sh"') < text.index(
        "for ((shard = 0; shard < DBSCAN_NUM_SHARDS; shard++))"
    )


def test_full_wrapper_records_source_and_validates_benchmark_outputs():
    text = script_text("submit_full_benchmark.sbatch")
    worker = script_text("submit_benchmark.sbatch")

    assert 'export DBSCAN_VALIDATE_KERNEL_OUTPUTS="${DBSCAN_VALIDATE_KERNEL_OUTPUTS:-1}"' in text
    assert "source_manifest.json" in text
    assert 'source_manifest_${stage}.json' in text
    assert "require_unchanged_source_tree 'pre_workers'" in text
    assert "require_unchanged_source_tree 'post_workers'" in text
    assert "source_tree_sha256" in text
    assert "DBSCAN_VALIDATE_KERNEL_OUTPUTS" in worker
    assert "runner_args+=(--validate-kernel-outputs)" in worker
    assert "merge_args+=(--validate-kernel-outputs)" in text


def test_full_wrapper_does_not_signal_reaped_worker_pids():
    text = script_text("submit_full_benchmark.sbatch")

    assert 'worker_pid="${PIDS[$shard]}"' in text
    assert 'unset "PIDS[$shard]"' in text
    assert "PIDS=()" in text
    assert text.index('unset "PIDS[$shard]"') < text.index(
        "if (( WORKER_STATUS != 0 ))"
    )


def test_worker_honors_explicit_warmup_choice():
    text = script_text("submit_benchmark.sbatch")

    assert 'case "${DBSCAN_WARMUP_CUDA:-1}" in' in text
    assert "runner_args+=(--warmup-cuda)" in text
    assert "runner_args+=(--no-warmup-cuda)" in text


def test_worker_validates_and_forwards_kernel_output_retention_mode():
    text = script_text("submit_benchmark.sbatch")

    assert 'RETAIN_KERNEL_OUTPUT_MODE="${DBSCAN_RETAIN_KERNEL_OUTPUT_MODE:-none}"' in text
    assert "none|multi_minpts" in text
    assert "DBSCAN_RETAIN_KERNEL_OUTPUT_MODE must be none or multi_minpts" in text
    assert 'runner_args+=(--retain-kernel-output-mode "${RETAIN_KERNEL_OUTPUT_MODE}")' in text


def test_full_and_worker_propagate_graph_backend_and_high_dimension_cases():
    full = script_text("submit_full_benchmark.sbatch")
    worker = script_text("submit_benchmark.sbatch")
    smoke = script_text("run_smoke_test.sh")

    assert 'export DBSCAN_GRAPH_BACKEND="${DBSCAN_GRAPH_BACKEND:-auto}"' in full
    assert '--graph-backend "${DBSCAN_GRAPH_BACKEND}"' in full
    assert '--graph-backend "${GRAPH_BACKEND}"' in worker
    assert "--graph-backend streaming" in smoke
    for dataset in (
        "heterogeneous_blobs_64d",
        "heterogeneous_blobs_128d",
        "heterogeneous_blobs_256d",
        "dense_blobs_64d",
        "dense_blobs_128d",
        "dense_blobs_256d",
    ):
        assert dataset in full


def test_backend_ab_wrapper_is_one_gpu_serial_and_has_the_five_fixed_arms():
    text = script_text("submit_backend_ab.sbatch")

    assert "#SBATCH --gres=gpu:1" in text
    assert '[[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]' in text
    assert "requires exactly one visible GPU" in text
    assert "ARM_NAMES=(auto packed csr streaming csr_tiled)" in text
    assert "ARM_GRAPH_BACKENDS=(auto packed csr streaming csr)" in text
    assert "ARM_DISTANCE_BACKENDS=(auto auto auto auto tiled)" in text
    assert 'for arm_index in "${!ARM_NAMES[@]}"' in text
    assert 'bash "${WORKER_SCRIPT}"' in text
    assert 'bash "${WORKER_SCRIPT}" &' not in text


def test_backend_ab_wrapper_fixes_the_regression_cases_and_validates_each_arm():
    text = script_text("submit_backend_ab.sbatch")

    for dataset in (
        "dense_blobs_12d",
        "dense_blobs_14d",
        "dense_blobs_16d",
        "moons_10d",
        "moons_12d",
        "moons_14d",
        "moons_16d",
        "rings_10d",
        "rings_12d",
        "rings_14d",
        "rings_16d",
    ):
        assert dataset in text
    assert "AB_N_POINTS=16000" in text
    assert 'AB_REPETITIONS="${DBSCAN_AB_REPETICOES:-5}"' in text
    assert "AB_SEED=42" in text
    assert "DBSCAN_VALIDATE_KERNEL_OUTPUTS=1" in text
    assert 'validate_arm "${arm_name}" "${graph_backend}" "${distance_backend}"' in text
    assert "invalid A/B arm coverage" in text
    assert "A/B arm contains one or more rows with erro" in text


def test_backend_ab_wrapper_records_provenance_status_and_combined_outputs():
    text = script_text("submit_backend_ab.sbatch")

    assert 'source "${SCRIPT_DIR}/_cluster_common.sh"' in text
    assert "write_source_manifest.py" in text
    assert '--output "${AB_OUTPUT_DIR}/source_manifest_${stage}.json"' in text
    assert "require_unchanged_source_tree 'pre_arms'" in text
    assert "require_unchanged_source_tree 'post_arms'" in text
    assert "ab_manifest.json" in text
    assert "binary_sha256" in text
    assert "write_job_status 'RUNNING' 'running'" in text
    assert "resultados_brutos_backend_ab.csv" in text
    assert "resultados_resumo_backend_ab.csv" in text
    assert "corretude_backend_ab.csv" in text
    assert "adjusted_rand_score" in text
    assert "adjusted_mutual_info_score" in text
    assert "not core_equal" in text
    assert "one common non-empty GPU identity" in text
    assert "flock -n 9" in text


def test_backend_ab_retains_and_validates_multi_minpts_outputs_before_publish():
    text = script_text("submit_backend_ab.sbatch")

    assert "export DBSCAN_RETAIN_KERNEL_OUTPUT_MODE=multi_minpts" in text
    assert '"retain_kernel_output_mode": "multi_minpts"' in text
    assert "missing retained multi_minpts" in text
    assert "invalid retained multi_minpts" in text
    assert "expected_output_bytes = n_minpts * n_points * 4" in text
    assert "DBSCAN_RETAIN_KERNEL_OUTPUT_MODE=multi_minpts" in text
    assert "No combined result was published" in text
    assert "published_path.unlink(missing_ok=True)" in text
    assert text.index("def load_retained_output(") < text.index(
        "combined_tmp.replace(combined_path)"
    )
    assert text.index("semantic mismatch:") < text.index(
        "combined_tmp.replace(combined_path)"
    )


def test_smoke_guards_empty_multi_eps_csr_outputs_and_metadata():
    smoke = script_text("run_smoke_test.sh")

    assert "multi_both_csr_empty_labels.bin" in smoke
    assert "multi_both_csr_empty_core.bin" in smoke
    assert "multi_both_csr_empty_counts.bin" in smoke
    assert '--counts-output "${WORK_DIR}/multi_both_csr_empty_counts.bin"' in smoke
    assert "8 2 2 2 0.0 0.05 1 2" in smoke
    assert "--distance-backend direct" in smoke
    assert "--graph-backend csr" in smoke
    assert '"multi_both_csr_empty": [singletons, noise, singletons, noise]' in smoke
    assert '"nnz": "0"' in smoke
    assert '"edge_levels_materialized": "1"' in smoke
    assert "expected_empty_csr_counts = np.ones((2, 8), dtype=np.int32)" in smoke
