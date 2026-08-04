#!/usr/bin/env bash
# Shared, source-only helpers for the UFV cluster scripts.

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  printf 'This file is a library; source it from another script.\n' >&2
  exit 2
fi

CUML_BASED_SCRIPTS_DIR="$(
  cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1
  pwd -P
)"
CUML_BASED_ROOT="${CUML_BASED_ROOT:-$(cd -- "${CUML_BASED_SCRIPTS_DIR}/.." && pwd -P)}"
CLUSTER_UFV_ROOT="${CLUSTER_UFV_ROOT:-$(cd -- "${CUML_BASED_ROOT}/.." && pwd -P)}"

cluster_log() {
  printf '[cluster_ufv] %s\n' "$*"
}

cluster_warn() {
  printf '[cluster_ufv] WARNING: %s\n' "$*" >&2
}

cluster_die() {
  printf '[cluster_ufv] ERROR: %s\n' "$*" >&2
  return 1
}

cluster_init_module_command() {
  local init_file

  if type module >/dev/null 2>&1; then
    return 0
  fi

  for init_file in \
    /etc/profile.d/modules.sh \
    /usr/share/Modules/init/bash \
    /usr/share/lmod/lmod/init/bash
  do
    if [[ -r "${init_file}" ]]; then
      # shellcheck disable=SC1090
      source "${init_file}"
      break
    fi
  done

  type module >/dev/null 2>&1
}

cluster_load_modules() {
  local modules_spec
  local -a modules

  if [[ "${UFV_SKIP_MODULES:-0}" == "1" ]]; then
    cluster_log 'module loading skipped (UFV_SKIP_MODULES=1)'
    return 0
  fi

  if [[ -n "${UFV_MODULE_HOOK:-}" ]]; then
    [[ -r "${UFV_MODULE_HOOK}" ]] ||
      cluster_die "UFV_MODULE_HOOK is not readable: ${UFV_MODULE_HOOK}" ||
      return 1
    cluster_log "sourcing module hook: ${UFV_MODULE_HOOK}"
    # shellcheck disable=SC1090
    source "${UFV_MODULE_HOOK}"
    return 0
  fi

  if ! cluster_init_module_command; then
    cluster_die \
      'the module command is unavailable; set UFV_MODULE_HOOK or UFV_SKIP_MODULES=1 only if the environment is already configured' ||
      return 1
  fi

  if [[ "${UFV_PURGE_MODULES:-1}" == "1" ]]; then
    module --force purge
  fi

  # These versions were confirmed by successful UFV jobs in July 2026.
  # Override UFV_MODULES if the site module tree changes.
  modules_spec="${UFV_MODULES:-GCCcore/13.3.0 CUDA/12.6.0 Python/3.12.3-GCCcore-13.3.0 CMake/3.29.3-GCCcore-13.3.0}"
  read -r -a modules <<<"${modules_spec}"
  if (( ${#modules[@]} == 0 )); then
    cluster_die 'UFV_MODULES resolved to an empty list' || return 1
  fi

  cluster_log "loading modules: ${modules[*]}"
  module load "${modules[@]}"
}

cluster_activate_python() {
  local activate_file=''

  export PYTHONNOUSERSITE=1

  if [[ "${CUML_BASED_SKIP_PYTHON_ENV:-0}" == "1" ]]; then
    cluster_log 'Python environment activation skipped (CUML_BASED_SKIP_PYTHON_ENV=1)'
    return 0
  fi

  if [[ -n "${CUML_BASED_ENV_HOOK:-}" ]]; then
    [[ -r "${CUML_BASED_ENV_HOOK}" ]] ||
      cluster_die "CUML_BASED_ENV_HOOK is not readable: ${CUML_BASED_ENV_HOOK}" ||
      return 1
    cluster_log "sourcing Python environment hook: ${CUML_BASED_ENV_HOOK}"
    # shellcheck disable=SC1090
    source "${CUML_BASED_ENV_HOOK}"
    return 0
  fi

  if [[ -n "${CUML_BASED_PYTHON_ACTIVATE:-}" ]]; then
    activate_file="${CUML_BASED_PYTHON_ACTIVATE}"
  elif [[ -r "${CLUSTER_UFV_ROOT}/.venv/bin/activate" ]]; then
    activate_file="${CLUSTER_UFV_ROOT}/.venv/bin/activate"
  elif [[ -r "${CUML_BASED_ROOT}/.venv/bin/activate" ]]; then
    activate_file="${CUML_BASED_ROOT}/.venv/bin/activate"
  fi

  if [[ -n "${activate_file}" ]]; then
    [[ -r "${activate_file}" ]] ||
      cluster_die "Python activation file is not readable: ${activate_file}" ||
      return 1
    cluster_log "activating Python environment: ${activate_file}"
    # shellcheck disable=SC1090
    source "${activate_file}"
  else
    cluster_warn \
      "no virtual environment found; expected ${CLUSTER_UFV_ROOT}/.venv/bin/activate or set CUML_BASED_PYTHON_ACTIVATE/CUML_BASED_ENV_HOOK"
  fi
}

cluster_configure_cpu_threads() {
  local threads="${DBSCAN_CPU_THREADS:-${SLURM_CPUS_PER_TASK:-1}}"

  [[ "${threads}" =~ ^[1-9][0-9]*$ ]] ||
    cluster_die "CPU thread count must be a positive integer, got '${threads}'" ||
    return 1

  export OMP_NUM_THREADS="${threads}"
  export MKL_NUM_THREADS="${threads}"
  export OPENBLAS_NUM_THREADS="${threads}"
  export NUMEXPR_NUM_THREADS="${threads}"
  export BLIS_NUM_THREADS="${threads}"
  export VECLIB_MAXIMUM_THREADS="${threads}"
  cluster_log "CPU threads for numerical libraries: ${threads}"
}

cluster_python() {
  if [[ -n "${PYTHON_BIN:-}" ]]; then
    command -v "${PYTHON_BIN}" >/dev/null 2>&1 ||
      cluster_die "PYTHON_BIN is not executable: ${PYTHON_BIN}" ||
      return 1
    printf '%s\n' "${PYTHON_BIN}"
  elif command -v python3 >/dev/null 2>&1; then
    command -v python3
  elif command -v python >/dev/null 2>&1; then
    command -v python
  else
    cluster_die 'neither python3 nor python is available' || return 1
  fi
}

cluster_normalize_cuda_arch() {
  local value="${1:-}"

  value="${value//[[:space:]]/}"
  value="${value#sm_}"
  value="${value#compute_}"
  value="${value//./}"

  if [[ ! "${value}" =~ ^[0-9]{2,3}$ ]]; then
    return 1
  fi

  printf '%s\n' "${value}"
}

cluster_detect_cuda_arch() {
  local configured=''
  local configured_normalized=''
  local detected=''
  local detected_normalized=''
  local python_bin=''
  local visible_device=''

  configured="${CUDA_ARCH:-${DBSCAN_CUDA_ARCH:-${CMAKE_CUDA_ARCHITECTURES:-}}}"
  if [[ -n "${configured}" ]]; then
    configured_normalized="$(cluster_normalize_cuda_arch "${configured}")" ||
      cluster_die "invalid CUDA architecture '${configured}'; use a value such as 75, 80, or 90" ||
      return 1
  fi

  python_bin="$(cluster_python 2>/dev/null || true)"
  if [[ -n "${python_bin}" ]]; then
    detected="$(
      "${python_bin}" - <<'PY' 2>/dev/null || true
try:
    import cupy as cp

    capability = cp.cuda.Device(0).compute_capability
    if isinstance(capability, bytes):
        capability = capability.decode()
    if isinstance(capability, (tuple, list)):
        capability = "".join(str(value) for value in capability)
    print(str(capability).replace(".", ""))
except Exception:
    pass
PY
    )"
  fi

  if [[ -z "${detected}" ]]; then
    visible_device="${CUDA_VISIBLE_DEVICES:-}"
    visible_device="${visible_device%%,*}"
  fi
  if [[ -z "${detected}" ]] &&
    command -v nvidia-smi >/dev/null 2>&1 &&
    [[ -n "${visible_device}" && "${visible_device}" != "-1" &&
       "${visible_device}" != "NoDevFiles" ]]
  then
    detected="$(
      nvidia-smi -i "${visible_device}" \
        --query-gpu=compute_cap --format=csv,noheader 2>/dev/null |
        sed -n '1{s/[[:space:]]//g;p;}' || true
    )"
  fi

  # Last fallback for a host without CuPy or CUDA_VISIBLE_DEVICES. Inside a
  # Slurm job the branches above normally select the allocated logical GPU.
  if [[ -z "${detected}" ]] && command -v nvidia-smi >/dev/null 2>&1; then
    detected="$(
      nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null |
        sed -n '1{s/[[:space:]]//g;p;}' || true
    )"
  fi

  if [[ -n "${detected}" ]]; then
    detected_normalized="$(cluster_normalize_cuda_arch "${detected}")" ||
      cluster_die "detected invalid CUDA architecture '${detected}'" ||
      return 1
    if [[ -n "${configured_normalized}" &&
          "${configured_normalized}" != "${detected_normalized}" ]]; then
      cluster_die \
        "configured CUDA architecture ${configured_normalized} does not match visible GPU ${detected_normalized}; unset stale CUDA_ARCH/DBSCAN_CUDA_ARCH/CMAKE_CUDA_ARCHITECTURES" ||
        return 1
    fi
    printf '%s\n' "${detected_normalized}"
    return 0
  fi

  if [[ -n "${configured_normalized}" ]]; then
    printf '%s\n' "${configured_normalized}"
    return 0
  fi

  cluster_die \
    'unable to detect compute capability; run inside a GPU allocation or set CUDA_ARCH explicitly (for example CUDA_ARCH=80)' ||
    return 1
}

cluster_require_gpu_job() {
  if [[ -z "${SLURM_JOB_ID:-}" && "${CUML_BASED_ALLOW_NON_SLURM_GPU:-0}" != "1" ]]; then
    cluster_die \
      'GPU work must run inside a Slurm allocation; set CUML_BASED_ALLOW_NON_SLURM_GPU=1 only on an approved non-Slurm GPU host' ||
      return 1
  fi

  command -v nvidia-smi >/dev/null 2>&1 ||
    cluster_die 'nvidia-smi is unavailable in this job' ||
    return 1
  nvidia-smi -L >/dev/null 2>&1 ||
    cluster_die 'no NVIDIA GPU is visible in this job' ||
    return 1
}

cluster_resolve_project_from_submit_dir() {
  local submit_dir="${SLURM_SUBMIT_DIR:-${PWD}}"
  local candidate
  local -a candidates=()

  if [[ -n "${CUML_BASED_ROOT_OVERRIDE:-}" ]]; then
    candidates+=("${CUML_BASED_ROOT_OVERRIDE}")
  fi
  candidates+=(
    "${submit_dir}"
    "${submit_dir}/.."
    "${submit_dir}/cuml_based"
    "${submit_dir}/cluster_ufv/cuml_based"
    "${submit_dir}/SSCAD 2026/cluster_ufv/cuml_based"
  )

  for candidate in "${candidates[@]}"; do
    if [[ -f "${candidate}/CMakeLists.txt" && -f "${candidate}/scripts/build_cluster_ufv.sh" ]]; then
      (
        cd -- "${candidate}"
        pwd -P
      )
      return 0
    fi
  done

  cluster_die \
    "cannot locate cuml_based from SLURM_SUBMIT_DIR=${submit_dir}; submit from cuml_based/ (or set CUML_BASED_ROOT_OVERRIDE)" ||
    return 1
}
