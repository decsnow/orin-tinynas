#!/usr/bin/env bash
# Build FP16 and INT8 TensorRT engines from Colab-exported ONNX.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ARTIFACTS="${REPO_ROOT}/artifacts"
ENGINES="${REPO_ROOT}/engines"

[[ -f "${REPO_ROOT}/.orin_env/paths.sh" ]] && source "${REPO_ROOT}/.orin_env/paths.sh"
if [[ -f "${HOME}/anaconda3/etc/profile.d/conda.sh" ]]; then
  source "${HOME}/anaconda3/etc/profile.d/conda.sh"
  conda activate orin-tinynas 2>/dev/null || true
fi
cd "${REPO_ROOT}"
PYTHON="${PYTHON:-python3}"

ONNX_BEST="${ARTIFACTS}/onnx/subnet_best.onnx"
ONNX_BASE="${ARTIFACTS}/onnx/mobilenetv2_baseline.onnx"
CALIB="${ARTIFACTS}/calibration/calib_cache.npy"
DEPLOY_CFG="${ARTIFACTS}/deploy_orin.json"

if [[ ! -f "${ONNX_BEST}" ]]; then
  echo "ERROR: ${ONNX_BEST} not found. Unzip artifacts.zip into ${ARTIFACTS}/"
  exit 1
fi

mkdir -p "${ENGINES}"

build_one() {
  local onnx="$1"
  local name="$2"
  echo "--- Building ${name} FP16 ---"
  "${PYTHON}" deploy/build_trt_engine.py \
    --onnx "${onnx}" \
    --output "${ENGINES}/${name}_fp16.plan" \
    --precision fp16 \
    --deploy-config "${DEPLOY_CFG}"

  echo "--- Building ${name} INT8 ---"
  "${PYTHON}" deploy/build_trt_engine.py \
    --onnx "${onnx}" \
    --output "${ENGINES}/${name}_int8.plan" \
    --precision int8 \
    --calib "${CALIB}" \
    --deploy-config "${DEPLOY_CFG}"
}

build_one "${ONNX_BEST}" "subnet_best"

if [[ -f "${ONNX_BASE}" ]]; then
  build_one "${ONNX_BASE}" "mobilenetv2_baseline"
fi

echo "Engines written to ${ENGINES}/"
ls -la "${ENGINES}/"
