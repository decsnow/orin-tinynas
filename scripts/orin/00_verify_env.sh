#!/usr/bin/env bash
# Verify env on Orin NX (JetPack 6) — conda optional, uses JetPack TensorRT + libcudart.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ENV_NAME="${ORIN_CONDA_ENV:-orin-tinynas}"

echo "=== Orin TinyNAS — environment verify ==="
echo "Repo root: ${REPO_ROOT}"

# CUDA from JetPack
if [[ -d /usr/local/cuda ]]; then
  export CUDA_HOME=/usr/local/cuda
  export PATH="${CUDA_HOME}/bin:${PATH}"
  export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
fi

# TensorRT from system Python packages
for PYDIST in /usr/lib/python3.10/dist-packages /usr/lib/python3/dist-packages; do
  if [[ -d "${PYDIST}/tensorrt" ]]; then
    export PYTHONPATH="${PYDIST}:${PYTHONPATH:-}"
    echo "Using system TensorRT from ${PYDIST}"
    break
  fi
done

# Prefer conda env if available
PYTHON="python3"
if [[ -f "${HOME}/anaconda3/etc/profile.d/conda.sh" ]]; then
  # shellcheck disable=SC1091
  source "${HOME}/anaconda3/etc/profile.d/conda.sh"
  if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
    conda activate "${ENV_NAME}"
    PYTHON="python"
    echo "Using conda env: ${ENV_NAME}"
  elif [[ -f "${REPO_ROOT}/environment-orin.yml" ]]; then
    echo "Creating conda env ${ENV_NAME}..."
    conda env create -f "${REPO_ROOT}/environment-orin.yml" || true
    conda activate "${ENV_NAME}" || true
    PYTHON="python"
  fi
fi

echo "Python: $(which ${PYTHON})"
${PYTHON} -m pip install -q onnx numpy 2>/dev/null || true

${PYTHON} - <<'PY'
import sys
import ctypes

try:
    import tensorrt as trt
    print(f"TensorRT OK: {trt.__version__}")
except ImportError:
    print("ERROR: import tensorrt failed. Set PYTHONPATH=/usr/lib/python3.10/dist-packages")
    sys.exit(1)

try:
    ctypes.CDLL("libcudart.so")
    print("libcudart OK")
except OSError as e:
    print(f"ERROR: libcudart.so: {e}")
    sys.exit(1)

sys.path.insert(0, ".")
from deploy.cuda_runtime import device_count
print(f"CUDA devices: {device_count()}")
PY

if [[ -f /etc/nv_tegra_release ]]; then
  echo "L4T: $(head -1 /etc/nv_tegra_release)"
fi

mkdir -p "${REPO_ROOT}/.orin_env"
{
  echo "export CUDA_HOME=\"${CUDA_HOME:-/usr/local/cuda}\""
  echo "export PATH=\"\${CUDA_HOME}/bin:\${PATH}\""
  echo "export LD_LIBRARY_PATH=\"\${CUDA_HOME}/lib64:\${LD_LIBRARY_PATH:-}\""
  [[ -n "${PYTHONPATH:-}" ]] && echo "export PYTHONPATH=\"${PYTHONPATH}\""
  if [[ -f "${HOME}/anaconda3/etc/profile.d/conda.sh" ]]; then
    echo "source \"${HOME}/anaconda3/etc/profile.d/conda.sh\""
    echo "conda activate ${ENV_NAME} 2>/dev/null || true"
  fi
} > "${REPO_ROOT}/.orin_env/paths.sh"

echo "=== Verify OK ==="
echo "Next: bash scripts/orin/01_build_engines.sh"
