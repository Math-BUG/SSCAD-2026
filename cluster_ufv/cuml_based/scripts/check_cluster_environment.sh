#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(
  cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1
  pwd -P
)"
# shellcheck source=_cluster_common.sh
source "${SCRIPT_DIR}/_cluster_common.sh"

cluster_load_modules
cluster_activate_python

section() {
  printf '\n== %s ==\n' "$1"
}

print_command_path() {
  local name="$1"
  if command -v "${name}" >/dev/null 2>&1; then
    printf '%s: %s\n' "${name}" "$(command -v "${name}")"
  else
    printf '%s: unavailable\n' "${name}"
  fi
}

section 'host and operating system'
printf 'hostname: %s\n' "$(hostname 2>/dev/null || printf unavailable)"
printf 'date: %s\n' "$(date --iso-8601=seconds 2>/dev/null || date)"
printf 'working_directory: %s\n' "${PWD}"
printf 'SLURM_JOB_ID: %s\n' "${SLURM_JOB_ID:-unset}"
printf 'SLURM_NODELIST: %s\n' "${SLURM_NODELIST:-unset}"
printf 'SLURM_CPUS_PER_TASK: %s\n' "${SLURM_CPUS_PER_TASK:-unset}"
printf 'SLURM_MEM_PER_NODE: %s\n' "${SLURM_MEM_PER_NODE:-unset}"
printf 'SLURM_MEM_PER_CPU: %s\n' "${SLURM_MEM_PER_CPU:-unset}"
printf 'SLURM_TIMELIMIT: %s\n' "${SLURM_TIMELIMIT:-unset}"
printf 'SLURM_JOB_GPUS: %s\n' "${SLURM_JOB_GPUS:-unset}"
printf 'SLURM_GPUS_ON_NODE: %s\n' "${SLURM_GPUS_ON_NODE:-unset}"
printf 'SLURM_TRES_PER_TASK: %s\n' "${SLURM_TRES_PER_TASK:-unset}"
printf 'CUDA_VISIBLE_DEVICES: %s\n' "${CUDA_VISIBLE_DEVICES:-unset}"
uname -a 2>&1 || true
if [[ -r /etc/os-release ]]; then
  sed -n \
    -e 's/^PRETTY_NAME=/os_pretty_name=/p' \
    -e 's/^ID=/os_id=/p' \
    -e 's/^VERSION_ID=/os_version_id=/p' \
    /etc/os-release
fi

section 'Slurm commands'
for command_name in sbatch squeue scontrol sacct scancel sinfo; do
  print_command_path "${command_name}"
done
if [[ -n "${SLURM_JOB_ID:-}" ]] && command -v scontrol >/dev/null 2>&1; then
  printf '\nActive allocation:\n'
  scontrol show job -dd "${SLURM_JOB_ID}" 2>&1 || true
fi

section 'loaded modules'
if type module >/dev/null 2>&1; then
  module list 2>&1 || true
else
  printf 'module: unavailable\n'
fi

section 'CUDA compiler'
print_command_path nvcc
if command -v nvcc >/dev/null 2>&1; then
  printf 'which nvcc: '
  which nvcc 2>&1 || true
  nvcc --version 2>&1 || true
fi

section 'CMake'
print_command_path cmake
if command -v cmake >/dev/null 2>&1; then
  cmake --version 2>&1 || true
fi

section 'NVIDIA driver and GPUs'
print_command_path nvidia-smi
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi 2>&1 || true
  printf '\nGPU name, compute capability, total memory, driver:\n'
  nvidia-smi \
    --query-gpu=name,compute_cap,memory.total,driver_version \
    --format=csv,noheader 2>&1 || true
fi

section 'Python, CuPy, and cuML'
PYTHON_PATH="$(cluster_python 2>/dev/null || true)"
if [[ -z "${PYTHON_PATH}" ]]; then
  printf 'python: unavailable\n'
else
  printf 'python executable: %s\n' "${PYTHON_PATH}"
  "${PYTHON_PATH}" --version 2>&1 || true
  "${PYTHON_PATH}" - <<'PY' 2>&1 || true
import sys

print("sys.executable:", sys.executable)

try:
    import cupy as cp
except Exception as exc:
    print(f"CuPy: unavailable ({type(exc).__name__}: {exc})")
else:
    print("CuPy version:", cp.__version__)
    try:
        device = cp.cuda.Device(0)
        props = cp.cuda.runtime.getDeviceProperties(device.id)
        name = props.get("name", "unknown")
        if isinstance(name, bytes):
            name = name.decode(errors="replace")
        capability = device.compute_capability
        if isinstance(capability, bytes):
            capability = capability.decode()
        free_bytes, total_bytes = cp.cuda.runtime.memGetInfo()
        print("GPU detected by CuPy:", name)
        print("compute capability:", capability)
        print("GPU total memory bytes:", int(total_bytes))
        print("GPU free memory bytes:", int(free_bytes))
    except Exception as exc:
        print(f"CuPy GPU query: unavailable ({type(exc).__name__}: {exc})")

try:
    import cuml
except Exception as exc:
    print(f"cuML: unavailable ({type(exc).__name__}: {exc})")
else:
    print("cuML version:", getattr(cuml, "__version__", "unknown"))
PY
fi

section 'recommended build setting'
if CUDA_ARCH_DETECTED="$(cluster_detect_cuda_arch 2>/dev/null)"; then
  printf 'CUDA_ARCH=%s\n' "${CUDA_ARCH_DETECTED}"
else
  printf 'CUDA_ARCH=unavailable (set it explicitly after checking the allocated GPU)\n'
fi

if [[ "${CHECK_REQUIRE_GPU:-0}" == "1" ]]; then
  cluster_require_gpu_job
fi
if [[ "${CHECK_REQUIRE_NVCC:-0}" == "1" ]]; then
  command -v nvcc >/dev/null 2>&1 ||
    cluster_die 'CHECK_REQUIRE_NVCC=1 but nvcc is unavailable'
fi
if [[ "${CHECK_REQUIRE_PYTHON:-0}" == "1" ]]; then
  [[ -n "${PYTHON_PATH}" ]] ||
    cluster_die 'CHECK_REQUIRE_PYTHON=1 but Python is unavailable'
fi
