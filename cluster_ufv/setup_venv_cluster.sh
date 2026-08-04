#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(
  cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1
  pwd -P
)"
cd -- "${SCRIPT_DIR}"

module --force purge
read -r -a ufv_modules <<< "${UFV_MODULES:-GCCcore/13.3.0 CUDA/12.6.0 Python/3.12.3-GCCcore-13.3.0 CMake/3.29.3-GCCcore-13.3.0}"
if [ "${#ufv_modules[@]}" -eq 0 ]; then
  printf 'UFV_MODULES resolved to an empty module list\n' >&2
  exit 2
fi
module load "${ufv_modules[@]}"

export PYTHONNOUSERSITE=1

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements_cluster.txt
python -m pip install -r cuml_based/requirements-test.txt

python - <<'PY'
import site
import sys

print("python:", sys.executable)
print("user site enabled:", site.ENABLE_USER_SITE)
try:
    import torch  # noqa: F401
except Exception:
    print("torch ausente na venv: ok")
else:
    print("AVISO: torch esta instalado nesta venv, mas este benchmark nao usa torch.")
    print("Para instalar cuML sem conflito, recrie a venv limpa antes.")
PY

if [ "${DBSCAN_INSTALL_CUML:-0}" = "1" ]; then
  python -m pip install -r requirements_cuml_cluster.txt
fi

python -c "import numpy, pandas, sklearn, matplotlib; print('deps basicas ok')"

if [ "${DBSCAN_INSTALL_CUML:-0}" = "1" ]; then
  python -c "import cupy; from cuml.cluster import DBSCAN; print('cuml ok')"
fi
